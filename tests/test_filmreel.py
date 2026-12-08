"""filmreel 的回归测试。"""

import os
import random
import struct
import sys
import tempfile
import tracemalloc
import unittest
import zlib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import filmreel as fr
from filmreel import (
    DATA_SIZE,
    FRAME_MARKER,
    HEADER_SIZE,
    SECTOR_SIZE,
    make_frame,
    pack,
    peak_to_peak,
    scan,
)

MEM_LIMIT = 512 * 1024


def lengths_cycle(m=384):
    cycle = (2, 4094, 8194, 98304)
    return [cycle[i % len(cycle)] for i in range(m)]


def build_feed(rng, m=384, bad_every=17):
    """384 帧备料；每 17 帧后插入该帧的坏 CRC 副本。"""
    good = []
    feed = []
    for i, length in enumerate(lengths_cycle(m)):
        payload = rng.randbytes(length)
        frame = make_frame(payload)
        good.append((i, payload, frame))
        feed.append(frame)
        if (i + 1) % bad_every == 0:
            bad = bytearray(frame)
            bad[-1] ^= 0xFF
            feed.append(bytes(bad))
    return good, feed


class FileTape:
    def __init__(self, path):
        self.path = path
        self.sizes = []
        self.n = 0
        self.read_calls = 0

    def append(self, sector):
        assert len(sector) == SECTOR_SIZE
        self.sizes.append(len(sector))
        with open(self.path, "ab") as fh:
            fh.write(sector)
        self.n += 1

    def read(self, i):
        self.read_calls += 1
        with open(self.path, "rb") as fh:
            fh.seek(i * SECTOR_SIZE)
            chunk = fh.read(SECTOR_SIZE)
        return chunk if len(chunk) == SECTOR_SIZE else None

    def read_hole(self, hole):
        def _read(i):
            return None if i in hole else self.read(i)
        return _read

    def read_foreign(self, foreign_vid, foreign_index):
        foreign = make_frame(b"\x11\x22" * 100)
        sector = fr._build_header(foreign_index, foreign_vid, 0, 0,
                                  len(foreign), 1)
        sector += foreign + b"\x00" * (DATA_SIZE - len(foreign))
        assert len(sector) == SECTOR_SIZE

        def _read(i):
            if i == foreign_index:
                return sector
            return self.read(i)
        return _read


class PackTests(unittest.TestCase):
    def test_accept_reject_counts_and_sector_size(self):
        rng = random.Random(9173)
        good, feed = build_feed(rng)
        with tempfile.TemporaryDirectory() as td:
            tape = FileTape(os.path.join(td, "t.bin"))
            sectors, accepted, rejected = pack(b"v" * 16, feed, tape.append)
        self.assertEqual(accepted, 384)
        self.assertEqual(rejected, 22)
        self.assertEqual(sectors, tape.n)
        self.assertTrue(all(s == SECTOR_SIZE for s in tape.sizes))

    def test_all_kinds_of_bad_frames_are_rejected_but_stream_continues(self):
        payload = b"\x01\x02" * 4
        good = make_frame(payload)
        cases = [
            b"XXXX" + good[4:],                       # 坏标识
            good[:4] + struct.pack("<I", 3) + good[8:],  # 错长（奇数）
            good[:4] + struct.pack("<I", 0) + good[8:],  # 错长（过短）
            good[:4] + struct.pack("<I", 98306) + good[8:],  # 错长（过长）
            good[:-3],                                # 截断
            good + b"\x00",                           # 尾随字节
            good[:-1] + bytes([good[-1] ^ 0x01]),     # 错 CRC
            b"",                                      # 空件
        ]
        frames = [good, *cases, make_frame(b"\xaa\xbb" * 2)]
        out = []
        sectors, accepted, rejected = pack(b"v" * 16, frames, out.append)
        self.assertEqual((accepted, rejected), (2, len(cases)))
        self.assertGreater(sectors, 0)
        items = list(scan(b"v" * 16, sectors, lambda i: out[i]))
        self.assertEqual([x[0] for x in items], [0, 1])
        self.assertEqual(items[0][1], payload)
        self.assertEqual(items[1][1], b"\xaa\xbb" * 2)

    def test_empty_and_all_rejected_produce_no_sectors(self):
        for frames in (iter(()), [b"bad", b"FR01xxxx"]):
            out = []
            sectors, accepted, rejected = pack(b"v" * 16, frames, out.append)
            self.assertEqual((sectors, accepted, len(out)), (0, 0, 0))

    def test_bad_volume_id(self):
        with self.assertRaises(ValueError):
            pack(b"short", [make_frame(b"\x00\x01")], lambda s: None)
        with self.assertRaises(ValueError):
            scan(b"short", 1, lambda i: None)

    def test_tape_size_bound(self):
        rng = random.Random(9173)
        good, feed = build_feed(rng)
        out = []
        sectors, accepted, rejected = pack(b"v" * 16, feed, out.append)
        self.assertEqual(accepted, 384)
        s_bytes = sum(len(p) for _, p, _ in good)
        limit = s_bytes + (s_bytes + 31) // 32 + 32768
        self.assertLessEqual(sectors * SECTOR_SIZE, limit)

    def test_single_huge_frame_spans_sectors(self):
        payload = bytes((j * 7) & 0xFF for j in range(98304))
        out = []
        sectors, accepted, rejected = pack(
            b"v" * 16, [make_frame(payload)], out.append)
        self.assertEqual((accepted, rejected), (1, 0))
        self.assertEqual(sectors, (len(make_frame(payload)) + DATA_SIZE - 1)
                         // DATA_SIZE)
        items = list(scan(b"v" * 16, sectors, lambda i: out[i]))
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0][0], 0)
        self.assertEqual(items[0][1], payload)
        self.assertEqual(items[0][3], 0)
        self.assertEqual(items[0][4], sectors - 1)


class ScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(9173)
        cls.good, cls.feed = build_feed(rng)
        cls.vid = bytes(range(16))
        cls.out = []
        cls.sectors, cls.accepted, cls.rejected = pack(
            cls.vid, cls.feed, cls.out.append)

    def test_forward_contents_and_numbering(self):
        items = list(scan(self.vid, self.sectors, lambda i: self.out[i]))
        self.assertEqual(len(items), 384)
        self.assertEqual([x[0] for x in items], list(range(384)))
        for (no, payload, _frame), item in zip(self.good, items):
            self.assertEqual(item[0], no)
            self.assertEqual(item[1], payload)
            self.assertEqual(item[2], peak_to_peak(payload))
            self.assertLessEqual(item[3], item[4])
            # 首末数据区与记录实际流位置一致
            start = self._record_offset(no)
            self.assertEqual(item[3], start // DATA_SIZE)
            self.assertEqual(item[4], (start + len(_frame) - 1) // DATA_SIZE)

    def _record_offset(self, frame_no):
        offset = 0
        for no, _payload, frame in self.good:
            if no == frame_no:
                return offset
            offset += len(frame)
        raise AssertionError

    def test_reverse_matches_forward_in_reverse_order(self):
        fwd = list(scan(self.vid, self.sectors, lambda i: self.out[i]))
        rev = list(scan(self.vid, self.sectors,
                        lambda i: self.out[i], reverse=True))
        self.assertEqual(rev, list(reversed(fwd)))

    def test_n_zero_reads_nothing(self):
        called = []
        self.assertEqual(list(scan(self.vid, 0, lambda i: called.append(i))),
                         [])
        self.assertEqual(called, [])

    def test_peak_to_peak_known_value(self):
        # 00 80 -> -32768, ff 7f -> 32767，峰峰值 65535
        self.assertEqual(peak_to_peak(bytes.fromhex("0080ff7f")), 65535)
        rng = random.Random(7)
        for _ in range(20):
            payload = rng.randbytes(rng.choice([2, 100, 4096, 98304]))
            samples = struct.unpack("<%dh" % (len(payload) // 2), payload)
            self.assertEqual(peak_to_peak(payload),
                             max(samples) - min(samples))

    def test_hole_drops_exactly_crossing_frames_both_directions(self):
        hole_sector = self.sectors // 2
        fwd = list(scan(self.vid, self.sectors,
                        lambda i: None if i == hole_sector else self.out[i]))
        rev = list(scan(self.vid, self.sectors,
                        lambda i: None if i == hole_sector else self.out[i],
                        reverse=True))
        expected = [
            item for item in
            scan(self.vid, self.sectors, lambda i: self.out[i])
            if not (item[3] <= hole_sector <= item[4])
        ]
        self.assertEqual(fwd, expected)
        self.assertEqual(rev, list(reversed(expected)))
        self.assertTrue(any(item[3] <= hole_sector <= item[4]
                            for item in scan(self.vid, self.sectors,
                                             lambda i: self.out[i])))
        # 帧号保持原编号，不重新编号
        self.assertEqual([x[0] for x in fwd],
                         [x[0] for x in expected])

    def test_foreign_same_address_sector_is_a_hole(self):
        foreign_vid = b"Z" * 16
        target = 3
        read = self._foreign_read(foreign_vid, target)
        fwd = list(scan(self.vid, self.sectors, read))
        read2 = self._foreign_read(foreign_vid, target)
        rev = list(scan(self.vid, self.sectors, read2, reverse=True))
        expected = [
            item for item in
            scan(self.vid, self.sectors, lambda i: self.out[i])
            if not (item[3] <= target <= item[4])
        ]
        self.assertEqual(fwd, expected)
        self.assertEqual(rev, list(reversed(expected)))

    def _foreign_read(self, foreign_vid, target):
        foreign = make_frame(b"\x11\x22" * 100)
        sector = fr._build_header(target, foreign_vid, 0, 0,
                                  len(foreign), 1)
        sector += foreign + b"\x00" * (DATA_SIZE - len(foreign))

        def _read(i):
            return sector if i == target else self.out[i]
        return _read

    def test_corrupted_header_is_hole(self):
        damaged = bytearray(self.out[2])
        damaged[5] ^= 0xFF  # 卷号字节被改写，头部 CRC 同时失配
        def read(i):
            return bytes(damaged) if i == 2 else self.out[i]
        fwd = list(scan(self.vid, self.sectors, read))
        expected = [
            item for item in
            scan(self.vid, self.sectors, lambda i: self.out[i])
            if not (item[3] <= 2 <= item[4])
        ]
        self.assertEqual(fwd, expected)

    def test_wrong_length_sector_is_hole(self):
        def read(i):
            return self.out[i][:-1] if i == 1 else self.out[i]
        items = list(scan(self.vid, self.sectors, read))
        expected = [
            item for item in
            scan(self.vid, self.sectors, lambda i: self.out[i])
            if not (item[3] <= 1 <= item[4])
        ]
        self.assertEqual(items, expected)

    def test_delivery_timing_forward(self):
        # 每件至迟在末次数据读取的下一次 read 调用中交付
        current = {"i": -1}

        def read(i):
            current["i"] = i
            return self.out[i]

        for item in scan(self.vid, self.sectors, read):
            self.assertLessEqual(current["i"], item[4] + 1)

    def test_delivery_timing_reverse(self):
        current = {"i": -1}

        def read(i):
            current["i"] = i
            return self.out[i]

        for item in scan(self.vid, self.sectors, read, reverse=True):
            # 倒读中件在其首数据区被读取时即可拼齐
            self.assertEqual(current["i"], item[3])

    def test_single_pass_read_count(self):
        for reverse in (False, True):
            seen = []
            order = list(scan(
                self.vid, self.sectors,
                lambda i: seen.append(i) or self.out[i], reverse=reverse))
            self.assertEqual(len(order), 384)
            self.assertEqual(seen,
                             list(range(self.sectors - 1, -1, -1))
                             if reverse else list(range(self.sectors)))
            self.assertEqual(len(seen), self.sectors)


class MemoryTests(unittest.TestCase):
    def test_pack_and_both_scans_peak_increment(self):
        rng = random.Random(9173)
        good, feed = build_feed(rng)
        vid = b"m" * 16
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "mem.bin")

            def append(sector):
                with open(path, "ab") as fh:
                    fh.write(sector)

            tracemalloc.start()
            base = tracemalloc.take_snapshot()
            sectors, accepted, rejected = pack(vid, iter(feed), append)
            peak = tracemalloc.take_snapshot()
            delta = sum(stat.size_diff for stat in
                        peak.compare_to(base, "filename"))
            tracemalloc.stop()
            self.assertEqual((accepted, rejected), (384, 22))
            self.assertLessEqual(delta, MEM_LIMIT, delta)

            def read(i):
                with open(path, "rb") as fh:
                    fh.seek(i * SECTOR_SIZE)
                    chunk = fh.read(SECTOR_SIZE)
                return chunk if len(chunk) == SECTOR_SIZE else None

            for reverse in (False, True):
                tracemalloc.start()
                base = tracemalloc.take_snapshot()
                count = 0
                for _item in scan(vid, sectors, read, reverse=reverse):
                    count += 1
                peak = tracemalloc.take_snapshot()
                delta = sum(stat.size_diff for stat in
                            peak.compare_to(base, "filename"))
                tracemalloc.stop()
                self.assertEqual(count, 384)
                self.assertLessEqual(delta, MEM_LIMIT,
                                     (reverse, delta))


if __name__ == "__main__":
    unittest.main(verbosity=2)
