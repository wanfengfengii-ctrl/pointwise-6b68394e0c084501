"""filmreel - 单遍帧卷打包与双向扇区扫描。

公开卷带格式（v1）
==================

卷带由若干 4096 字节定长扇区顺序组成，每个扇区::

    偏移  长度  字段
    0     4     魔数 u32 LE，固定 0x31545246（ASCII "FRT1"）
    4     16    卷号 v（16 字节，卷内唯一）
    20    4     扇区序号 u32 LE，从 0 开始
    24    4     帧游标 u32 LE：起点流偏移落在本扇区数据起点之前的记录数
    28    8     首记录边界 u64 LE：>= 本扇区数据起点的最小记录起点流偏移；
                                   若本扇区完全处于一条记录中段，则为流长度
    36    4     已用字节 u32 LE：本扇区数据区属于流的字节数（<= 4048），
                                   其余为零填充
    40    4     总帧数 u32 LE：全卷已收录帧总数，仅末扇区非零
    44    4     头部 CRC32 u32 LE，校验偏移 [0, 44) 的字节

数据区为 48..4096 共 4048 字节。所有扇区的数据区首尾相接构成一条连续
字节流，扇区 i 的数据起点流偏移为 ``i * 4048``。

流中每条帧记录自描述、小端、连续仅存一份::

    b"FR01" + u32 原样长度 L + L 字节原样 + u32 CRC32

尾部 CRC32 校验其之前的全部记录字节（即标记、长度字与原样）。
合法原样长度为偶数且 2 <= L <= 98304。

:func:`pack` 逐帧单遍消费可迭代对象，只通过 ``append`` 回调追加完整的
4096 字节扇区；:func:`scan` 对 n 个扇区逐号单遍读取（正向或反向），
以生成器逐件交付，堆内只保留有界暂存。
"""

from __future__ import annotations

import struct
import zlib
from collections import deque
from typing import Callable, Iterable, Iterator, Optional, Tuple

__all__ = [
    "SECTOR_SIZE",
    "HEADER_SIZE",
    "DATA_SIZE",
    "MAGIC",
    "FRAME_MARKER",
    "MIN_PAYLOAD",
    "MAX_PAYLOAD",
    "pack",
    "scan",
    "peak_to_peak",
]

SECTOR_SIZE = 4096
HEADER_SIZE = 48
DATA_SIZE = SECTOR_SIZE - HEADER_SIZE  # 4048
MAGIC = 0x31545246  # b"FRT1" 的小端 u32
FRAME_MARKER = b"FR01"
MIN_PAYLOAD = 2
MAX_PAYLOAD = 98304

_HDR_PREFIX = struct.Struct("<I16sIIQII")  # 44 字节，不含头部 CRC
assert _HDR_PREFIX.size == 44
_FRAME_HEAD = struct.Struct("<4sI")
_U32 = struct.Struct("<I")
_PP_CHUNK_SAMPLES = 2048  # 峰峰值流式计算的块大小（样本数）


def _build_header(index: int, vid: bytes, cursor: int, head_offset: int,
                  used: int, total_frames: int) -> bytes:
    prefix = _HDR_PREFIX.pack(
        MAGIC, vid, index, cursor, head_offset, used, total_frames
    )
    return prefix + _U32.pack(zlib.crc32(prefix) & 0xFFFFFFFF)


def _parse_header(vid: bytes, index: int, raw: bytes) -> Optional[Tuple[int, int, int]]:
    """校验扇区头，返回 (帧游标, 首记录边界, 已用字节)；不合格返回 None。"""
    if raw is None or len(raw) != SECTOR_SIZE:
        return None
    prefix = raw[:44]
    magic, raw_vid, raw_index, cursor, head_offset, used, total = _HDR_PREFIX.unpack(prefix)
    if magic != MAGIC:
        return None
    if raw_vid != vid or raw_index != index:
        return None
    if zlib.crc32(prefix) & 0xFFFFFFFF != _U32.unpack(raw[44:48])[0]:
        return None
    if used > DATA_SIZE:
        return None
    if head_offset < index * DATA_SIZE:
        return None
    return cursor, head_offset, used


def _valid_frame(frame: bytes) -> Optional[int]:
    """返回合法帧的原样长度 L，否则返回 None。"""
    if len(frame) < 8 or frame[:4] != FRAME_MARKER:
        return None
    length = _U32.unpack(frame[4:8])[0]
    if length < MIN_PAYLOAD or length > MAX_PAYLOAD or length & 1:
        return None
    if len(frame) != 12 + length:  # 截断或尾随字节均拒件（含 4B 尾 CRC）
        return None
    expect_crc = _U32.unpack(frame[8 + length:8 + length + 4])[0]
    if (zlib.crc32(frame[:4 + length]) & 0xFFFFFFFF) != expect_crc:
        return None
    return length


def make_frame(payload: bytes) -> bytes:
    """按公开格式构造一帧（便于备料与演示）。"""
    length = len(payload)
    if length < MIN_PAYLOAD or length > MAX_PAYLOAD or length & 1:
        raise ValueError("payload length must be an even number in [2, 98304]")
    head = _FRAME_HEAD.pack(FRAME_MARKER, length) + payload
    return head + _U32.pack(zlib.crc32(head[:4 + length]) & 0xFFFFFFFF)


def pack(v: bytes, frames: Iterable[bytes],
         append: Callable[[bytes], None]) -> Tuple[int, int, int]:
    """逐帧单遍收录并以 4096 字节扇区追加写出。

    参数:
        v: 16 字节卷号。
        frames: 帧记录可迭代对象，每个元素应为完整的
            ``FR01|u32|原样|u32CRC`` 字节串；坏标识、错长、截断、错 CRC
            或带尾随字节的件被拒，后续件照常收录。
        append: 回调，仅接收恰好 4096 字节的完整扇区。

    返回:
        (追加扇区数, 收件数, 拒件数)
    """
    if not isinstance(v, (bytes, bytearray, memoryview)) or len(v) != 16:
        raise ValueError("v must be exactly 16 bytes")
    vid = bytes(v)

    accepted = 0
    rejected = 0
    sectors = 0

    stream = bytearray()          # 尚未成扇区的流尾，起点流偏移 = base_off
    base_off = 0
    starts = deque()              # 未越过切分边界的记录起点（绝对流偏移）
    passed = 0                    # 已落在切分边界之前的记录起点数
    queued = deque()              # 延迟写出的 (header_kwargs, data4048)
    stream_len = 0

    def flush_ready() -> None:
        nonlocal sectors
        while queued and queued[0][0]["head_offset"] is not None:
            kwargs, data = queued.popleft()
            sector = _build_header(**kwargs) + data
            assert len(sector) == SECTOR_SIZE
            append(sector)
            sectors += 1

    for frame in frames:
        if not isinstance(frame, (bytes, bytearray, memoryview)):
            rejected += 1
            continue
        frame = bytes(frame)
        if _valid_frame(frame) is None:
            rejected += 1
            continue

        starts.append(stream_len)
        stream.extend(frame)
        stream_len += len(frame)
        accepted += 1

        # 新记录起点 P 可填补此前整段处于记录中段的扇区头边界。
        for kwargs, _data in queued:
            if kwargs["head_offset"] is None:
                kwargs["head_offset"] = stream_len - len(frame)
        flush_ready()

        # 切出所有已满的 4048 字节数据区。
        while len(stream) >= DATA_SIZE:
            boundary = base_off
            while starts and starts[0] < boundary:
                starts.popleft()
                passed += 1
            data = bytes(stream[:DATA_SIZE])
            del stream[:DATA_SIZE]
            base_off += DATA_SIZE
            head = starts[0] if starts else None  # 本扇区可能整体处于记录中段
            queued.append((
                {
                    "index": sectors + len(queued),
                    "vid": vid,
                    "cursor": passed,
                    "head_offset": head,
                    "used": DATA_SIZE,
                    "total_frames": 0,
                },
                data,
            ))
            flush_ready()

    if accepted:
        # 末扇区（流尾可能不足一个数据区）。
        boundary = base_off
        while starts and starts[0] < boundary:
            starts.popleft()
            passed += 1
        tail = bytes(stream)
        used = len(tail)
        head = starts[0] if starts else stream_len
        queued.append((
            {
                "index": sectors + len(queued),
                "vid": vid,
                "cursor": passed,
                "head_offset": head,
                "used": used,
                "total_frames": accepted,
            },
            tail + b"\x00" * (DATA_SIZE - used),
        ))
        for kwargs, _data in queued:
            if kwargs["head_offset"] is None:
                kwargs["head_offset"] = stream_len
        flush_ready()

    return sectors, accepted, rejected


def peak_to_peak(payload: bytes) -> int:
    """按小端 i16 序列计算峰峰值（最大值减最小值，结果 0..65535）。"""
    count = len(payload) // 2
    if count == 0:
        return 0
    lo = 32767
    hi = -32768
    offset = 0
    while offset < count:
        chunk = min(_PP_CHUNK_SAMPLES, count - offset)
        for sample in struct.unpack_from("<%dh" % chunk, payload, offset * 2):
            if sample < lo:
                lo = sample
            if sample > hi:
                hi = sample
        offset += chunk
    return hi - lo


def _open_sector(vid: bytes, i: int, raw: Optional[bytes]):
    parsed = _parse_header(vid, i, raw)
    if parsed is None:
        return None
    cursor, head_offset, used = parsed
    return cursor, head_offset, used, raw[HEADER_SIZE:HEADER_SIZE + used]


def _emit(record: bytes, frame_no: int, first_sector: int,
          last_sector: int) -> Optional[Tuple[int, bytes, int, int, int]]:
    length = _valid_frame(record)
    if length is None:
        return None
    payload = record[8:8 + length]
    return (frame_no, bytes(payload), peak_to_peak(payload),
            first_sector, last_sector)


def _scan_forward(vid: bytes, n: int,
                  read: Callable[[int], Optional[bytes]]
                  ) -> Iterator[Tuple[int, bytes, int, int, int]]:
    frame_no = 0
    rec = bytearray()
    need = 0                 # 当前记录期望总长度；0 表示尚待读记录头
    rec_start = 0
    first_sector = 0
    resync = True

    for i in range(n):
        sec = _open_sector(vid, i, read(i))
        if sec is None:
            # 单区缺失或异卷同址：丢弃跨过该区的在途记录。
            rec.clear()
            need = 0
            resync = True
            continue
        cursor, head_offset, used, data = sec
        boundary = i * DATA_SIZE
        end = boundary + used

        if resync:
            if head_offset > end:
                continue  # 整扇区处于一条记录中段，等后续扇区的边界
            p = head_offset - boundary
            frame_no = cursor
            rec.clear()
            need = 0
            resync = False
        else:
            p = 0

        while p < used:
            if need == 0:
                if not rec:
                    rec_start = boundary + p
                    first_sector = i
                take = min(8 - len(rec), used - p)
                rec.extend(data[p:p + take])
                p += take
                if len(rec) == 8:
                    if rec[:4] != FRAME_MARKER:
                        rec.clear()
                        resync = True
                        break
                    length = _U32.unpack(rec[4:8])[0]
                    if length < MIN_PAYLOAD or length > MAX_PAYLOAD or length & 1:
                        rec.clear()
                        resync = True
                        break
                    need = 12 + length  # 8B 记录头 + 原样 + 4B 尾 CRC
            if need:
                take = min(need - len(rec), used - p)
                rec.extend(data[p:p + take])
                p += take
                if len(rec) == need:
                    item = _emit(bytes(rec), frame_no, first_sector,
                                 (boundary + p - 1) // DATA_SIZE)
                    if item is not None:
                        yield item
                    frame_no += 1
                    rec.clear()
                    need = 0


def _scan_reverse(vid: bytes, n: int,
                  read: Callable[[int], Optional[bytes]]
                  ) -> Iterator[Tuple[int, bytes, int, int, int]]:
    # 反向单遍状态机。
    #
    # 自高号向低号逐扇区读取。每条跨区记录先露出其在高号扇区的尾段，作为
    # 唯一“在途记录”逐扇区累积（pend），直到某扇区出现它的记录起点才拼齐
    # 交付。同一时刻至多一条在途记录：一条记录未在更低扇区闭合前，更高号
    # 侧不会另起一条未闭合记录。
    #
    # 一个数据窗 [0,used) 以头边界 cut 划分：
    #   窗首 [0,cut)：一条“起点在更低扇区”的记录尾段，处理完本窗后成为新
    #                 的在途记录；
    #   [cut,used)：自 cut 起枚举记录（头游标给帧号），末条 is_upper 闭合
    #                 上一扇区传来的在途记录；其余为完整记录，倒序交付。
    #
    # 坏扇区不依赖易出错的洞标记传播：读取时把坏扇区号压成连续区间列表
    # hole_ranges（反向读取号递减，相邻坏区天然合并），每条记录闭合时用其
    # 真实首/末数据区与区间求重叠，恰好剔除经过坏扇区的件。区间数与坏扇区
    # 的连续段数成正比，堆占用与坏扇区总数解耦。
    pend: Optional[bytes] = None
    hole_ranges = []  # [lo, hi] 闭区间，按 lo 严格递减（反向读取顺序）追加

    def touches_hole(first_sector: int, last_sector: int) -> bool:
        # 区间按 lo 递减；先遇高号区间。lo > last 时该区间整体在记录之上，
        # 继续看更低区间；一旦 lo <= last 且 hi >= first 即重叠。
        for lo, hi in hole_ranges:
            if hi < first_sector:
                return False  # 本区间及后续号更小，都在记录范围之下
            if lo <= last_sector:
                return True
        return False

    for i in range(n - 1, -1, -1):
        sec = _open_sector(vid, i, read(i))
        if sec is None:
            # 坏扇区：在途记录字节作废；坏区号并入（或续接）当前区间。
            if hole_ranges and hole_ranges[-1][0] == i + 1:
                hole_ranges[-1][0] = i
            else:
                hole_ranges.append([i, i])
            pend = None
            continue
        cursor, head_offset, used, data = sec
        boundary = i * DATA_SIZE
        end = boundary + used
        cut = head_offset - boundary

        # 枚举起点位于 [cut, used) 内的记录；末项可能是上跨含起点段。
        recs = []  # (起点, 终点, 帧号, 窗内字节, 是否上跨)
        p = cut
        j = 0
        while p + 8 <= used:
            marker, length = _FRAME_HEAD.unpack_from(data, p)
            if marker != FRAME_MARKER or length < MIN_PAYLOAD \
                    or length > MAX_PAYLOAD or length & 1:
                break
            total = 12 + length  # 8B 记录头 + 原样 + 4B 尾 CRC
            r_start = boundary + p
            r_end = r_start + total
            frame_no = cursor + j
            if p + total <= used:
                recs.append((r_start, r_end, frame_no,
                             bytes(data[p:p + total]), False))
                p += total
                j += 1
            else:
                # 终点越过窗尾即上跨；若恰好结束于流末（最后一条记录），
                # 它在本扇区已完整，按普通件处理。
                is_upper = r_end != end
                recs.append((r_start, r_end, frame_no,
                             bytes(data[p:used]), is_upper))
                if is_upper:
                    break
                p = used
                j += 1

        # 残余 [p,used)（不足一个记录头）：记录头本身跨扇区，本窗只留片段，
        # 仍作为在途记录的含起点段；末数据区由拼齐后的真实长度给出。
        if p < used:
            recs.append((boundary + p, end, cursor + j,
                         bytes(data[p:used]), True))
            p = used

        if not recs:
            # 整窗无记录起点：全部属于在途记录中段，前置累积继续寻起点。
            if pend is not None:
                pend = bytes(data) + pend
            elif used:
                pend = bytes(data)
            continue

        # ① 末条 upper 项：闭合在途记录（本窗前缀 + 累积尾段）。
        if recs[-1][4]:
            r_start, _r_end, frame_no, prefix, _ = recs.pop()
            full = prefix + pend if pend is not None else prefix
            first_sector = r_start // DATA_SIZE
            last_sector = (r_start + len(full) - 1) // DATA_SIZE
            # 恰好剔除原样经过任一坏扇区的件。
            if not touches_hole(first_sector, last_sector):
                item = _emit(full, frame_no, first_sector, last_sector)
                if item is not None:
                    yield item
            pend = None

        # ② 其余完整记录（含流末记录）按帧号倒序交付；同样按扇区范围判洞。
        for r_start, r_end, frame_no, blob, is_upper in reversed(recs):
            if is_upper:
                continue
            first_sector = r_start // DATA_SIZE
            last_sector = (r_end - 1) // DATA_SIZE
            if touches_hole(first_sector, last_sector):
                continue
            item = _emit(blob, frame_no, first_sector, last_sector)
            if item is not None:
                yield item

        # ③ 窗首 cut 尾段成为新在途记录（起点在更低扇区），向下寻起点。
        pend = bytes(data[:cut]) if cut > 0 else None


def scan(v: bytes, n: int, read: Callable[[int], Optional[bytes]],
         reverse: bool = False
         ) -> Iterator[Tuple[int, bytes, int, int, int]]:
    """单遍逐号读取 n 个扇区并迭代交付帧件。

    参数:
        v: 16 字节卷号。
        n: 本卷待读扇区数，read 会被恰好调用 n 次，号从 0 计。
        read: ``read(i)`` 返回完整 4096 字节扇区，缺失或换入异卷同址
            整区时返回 None。
        reverse: True 时从 n-1 到 0 读，按帧号倒序交付。

    每件交付 ``(原帧号, 原样, 峰峰值, 首数据区, 末数据区)``；原样经过
    缺失/异卷扇区的件恰被剔除，其余件正常交付。件至迟在其末次数据读取
    的下一次 read 之前交付。
    """
    if not isinstance(v, (bytes, bytearray, memoryview)) or len(v) != 16:
        raise ValueError("v must be exactly 16 bytes")
    vid = bytes(v)
    if reverse:
        return _scan_reverse(vid, n, read)
    return _scan_forward(vid, n, read)
