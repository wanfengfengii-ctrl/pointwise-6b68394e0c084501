"""filmreel 演示：受控拒件、卷带打包、坏扇区剔除与双向读取。

运行：python3 -B demo_filmreel.py
退出码非零表示演示自检失败。
"""

import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import filmreel as fr
from filmreel import DATA_SIZE, SECTOR_SIZE, make_frame, pack, scan

CYCLE = (2, 4094, 8194, 98304)
BAD_EVERY = 17
VID = bytes.fromhex("0123456789abcdeffedcba9876543210")


def build_feed():
    """Random(9173) 造 384 帧；每 17 帧插一个坏 CRC 副本。"""
    rng = random.Random(9173)
    good_payloads = []
    feed = []
    for i in range(384):
        payload = rng.randbytes(CYCLE[i % len(CYCLE)])
        frame = make_frame(payload)
        good_payloads.append(payload)
        feed.append(frame)
        if (i + 1) % BAD_EVERY == 0:
            bad = bytearray(frame)
            bad[-1] ^= 0xFF  # 仅翻转尾 CRC 字节，制造坏 CRC 副本
            feed.append(bytes(bad))
    return good_payloads, feed


def main() -> int:
    good_payloads, feed = build_feed()
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "reel.bin")
        sectors = []

        def append(sector: bytes) -> None:
            assert len(sector) == SECTOR_SIZE
            sectors.append(sector)
            with open(path, "ab") as fh:
                fh.write(sector)

        # 1) 打包：坏 CRC 副本必须被拒，好件照常收录，只追加 4KiB 扇区。
        n_sectors, accepted, rejected = pack(VID, iter(feed), append)
        print("== pack ==")
        print(f"投入={len(feed)} 收件={accepted} 拒件={rejected} 扇区={n_sectors}")
        if accepted != 384 or rejected != 22:
            print("FAIL: 收件/拒件计数不符")
            return 1
        if any(len(s) != SECTOR_SIZE for s in sectors):
            print("FAIL: 存在非 4KiB 扇区")
            return 1

        s_bytes = sum(len(p) for p in good_payloads)
        tape_bytes = n_sectors * SECTOR_SIZE
        bound = s_bytes + (s_bytes + 31) // 32 + 32768
        print(f"卷带={tape_bytes}B 上限 S+ceil(S/32)+32768={bound}B "
              f"满足={tape_bytes <= bound}")
        if tape_bytes > bound:
            print("FAIL: 卷带超过体积上限")
            return 1

        def read_sector(i):
            with open(path, "rb") as fh:
                fh.seek(i * SECTOR_SIZE)
                chunk = fh.read(SECTOR_SIZE)
            return chunk if len(chunk) == SECTOR_SIZE else None

        # 2) 正向读取：384 好件，帧号 0..383，原样与备料一致。
        forward = list(scan(VID, n_sectors, read_sector))
        print("\n== forward scan ==")
        print(f"交付={len(forward)} 首件帧号={forward[0][0]} "
              f"末件帧号={forward[-1][0]}")
        if [x[0] for x in forward] != list(range(384)):
            print("FAIL: 正向帧号序列错误")
            return 1
        if any(item[1] != good_payloads[item[0]] for item in forward):
            print("FAIL: 正向原样与备料不一致")
            return 1
        sample = forward[17]
        print(f"抽样帧{sample[0]}: 原样{len(sample[1])}B 峰峰值={sample[2]} "
              f"首数据区={sample[3]} 末数据区={sample[4]}")
        if sample[2] != fr.peak_to_peak(sample[1]):
            print("FAIL: 峰峰值不符")
            return 1

        # 3) 坏扇区：把一个扇区换成异卷同址整区，恰剔除经过它的件。
        target = n_sectors // 2
        foreign_payload = b"\x5a\xa5" * 64
        foreign = make_frame(foreign_payload)
        foreign_sector = fr._build_header(
            target, b"Z" * 16, target, 0, len(foreign), 1
        ) + foreign + b"\x00" * (DATA_SIZE - len(foreign))

        def read_foreign(i):
            return foreign_sector if i == target else read_sector(i)

        holed = list(scan(VID, n_sectors, read_foreign))
        dropped = [x[0] for x in forward
                   if x[3] <= target <= x[4]]
        kept = [x[0] for x in forward
                if not (x[3] <= target <= x[4])]
        print("\n== foreign same-address sector ==")
        print(f"异卷同址扇区={target} 剔除件={dropped} 保留={len(holed)}")
        if [x[0] for x in holed] != kept:
            print("FAIL: 异卷扇区剔除集合错误")
            return 1
        if not dropped:
            print("FAIL: 应当至少剔除一件")
            return 1

        # 4) 反向读取：无洞时与正向严格逆序一致；有洞时剔除集合同样生效。
        reverse = list(scan(VID, n_sectors, read_sector, reverse=True))
        reverse_holed = list(scan(VID, n_sectors, read_foreign, reverse=True))
        print("\n== reverse scan ==")
        print(f"无洞交付={len(reverse)} 首件帧号={reverse[0][0]} "
              f"末件帧号={reverse[-1][0]}")
        if reverse != list(reversed(forward)):
            print("FAIL: 反向结果不是正向的严格逆序")
            return 1
        if [x[0] for x in reverse_holed] != list(reversed(kept)):
            print("FAIL: 反向异卷剔除集合错误")
            return 1
        print(f"异卷下反向交付={len(reverse_holed)}（剔除 {len(dropped)} 件）")

        print("\nALL DEMO CHECKS PASSED")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
