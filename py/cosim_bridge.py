"""
Interactive Python <-> ModelSim RTL Co-Simulation Bridge (Week 4 System).
Launches a persistent headless ModelSim (`vsim -c`) session so the 64 MB
emulated HBM (SDRAM) retains live multi-head KV-Cache across Prefill and
autoregressive Decode steps without restarting the simulator.
"""

import math
import os
import subprocess
import time
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


VSIM_EXE = r"C:\altera\13.0sp1\modelsim_ase\win32aloem\vsim.exe"
ROOT_DIR = r"c:\Users\diego\OneDrive\Documents\STUDY_MATERIAL\Capstone"
COSIM_DO = os.path.join(ROOT_DIR, "Summary", "week4", "system", "sim", "run_cosim.do")
SIM_DIR = r"E:\AI_local\Capstone\week4_sim"

FXP_FRAC = 5
QMAX_S8 = 127
NEG_INF = -128
U13_MAX = (1 << 13) - 1
U16_MAX = (1 << 16) - 1
S21_MIN = -(1 << 20)
S21_MAX = (1 << 20) - 1
S24_MIN = -(1 << 23)
S24_MAX = (1 << 23) - 1
S40_MIN = -(1 << 39)
S40_MAX = (1 << 39) - 1

def _load_rom_exp_from_mif() -> np.ndarray:
    mif_path = os.path.join(ROOT_DIR, "Summary", "week4", "system", "rtl", "sram_exp.mif")
    lut = np.zeros(256, dtype=np.int64)
    with open(mif_path, "r", encoding="ascii") as f_mif:
        for line in f_mif:
            s = line.strip()
            if ":" in s and not s.startswith("--") and not s.startswith("["):
                lhs, rhs = s.rstrip(";").split(":", 1)
                addr = int(lhs.strip(), 16)
                val = int(rhs.strip(), 16)
                if 0 <= addr < 256:
                    lut[addr] = val
    return lut


ROM_EXP = _load_rom_exp_from_mif()


def quant_s2_5(x_fp: np.ndarray) -> np.ndarray:
    """Quantize float array to symmetric signed 8-bit S2.5 [-127, +127]."""
    raw = np.floor(x_fp.astype(np.float64) * (1 << FXP_FRAC) + 0.5)
    return np.clip(raw, -QMAX_S8, QMAX_S8).astype(np.int8)


def dequant_s2_5(x_int: np.ndarray) -> np.ndarray:
    """Dequantize signed 8-bit S2.5 integer array back to float32."""
    return x_int.astype(np.float32) / float(1 << FXP_FRAC)


def golden_tiled_flash_attn_head(
    q_s8: np.ndarray,
    k_s8: np.ndarray,
    v_s8: np.ndarray,
    past_len: int = 0,
    scale_en: bool = True,
    br: int = 32,
    bc: int = 32,
) -> np.ndarray:
    """Bit-accurate Python Golden Model matching accel_top + core_online_softmax."""
    q_raw = q_s8.astype(np.int64)
    k_raw = k_s8.astype(np.int64)
    v_raw = v_s8.astype(np.int64)

    t_q, dim = q_raw.shape
    t_kv = k_raw.shape[0]

    qk_shift = 8 if scale_en else 5
    qk_bias = 1 << (qk_shift - 1)

    eff_br = 1 if t_q == 1 else br
    o_out = np.zeros((t_q, dim), dtype=np.int64)

    for r_start in range(0, t_q, eff_br):
        r_end = min(r_start + eff_br, t_q)
        r_len = r_end - r_start
        q_tile = q_raw[r_start:r_end]

        m_i = np.full(r_len, NEG_INF, dtype=np.int64)
        l_i = np.zeros(r_len, dtype=np.int64)
        o_i = np.zeros((r_len, dim), dtype=np.int64)

        g_rows = np.arange(past_len + r_start, past_len + r_end, dtype=np.int64)[:, None]
        max_valid_col = (t_kv - 1) if t_q == 1 else (past_len + r_end - 1)

        for c_start in range(0, t_kv, bc):
            if c_start > max_valid_col:
                break
            c_end = min(c_start + bc, t_kv)
            k_tile = k_raw[c_start:c_end]
            v_tile = v_raw[c_start:c_end]
            g_cols = np.arange(c_start, c_end, dtype=np.int64)[None, :]

            s_acc = np.clip(q_tile @ k_tile.T, S21_MIN, S21_MAX)
            s_ij = np.clip((s_acc + qk_bias) >> qk_shift, -QMAX_S8, QMAX_S8)
            if t_q == 1:
                s_mask = s_ij
            else:
                s_mask = np.where(g_cols > g_rows, NEG_INF, s_ij)

            m_ij = np.max(s_mask, axis=1)
            delta_p = np.clip(m_ij[:, None] - s_mask, 0, 255)
            p_ij = np.where(s_mask != NEG_INF, ROM_EXP[delta_p], 0)
            l_ij = np.clip(np.sum(p_ij, axis=1), 0, U13_MAX)

            m_new = np.maximum(m_i, m_ij)
            e1 = np.where(m_i != NEG_INF, ROM_EXP[np.clip(m_new - m_i, 0, 255)], 0)
            e2 = np.where(m_ij != NEG_INF, ROM_EXP[np.clip(m_new - m_ij, 0, 255)], 0)

            alpha = np.clip((l_i * e1 + 64) >> 7, 0, U16_MAX)
            t2_val = np.clip((l_ij * e2 + 64) >> 7, 0, U16_MAX)
            l_new = np.clip(alpha + t2_val, 0, U16_MAX)

            c_mat = np.clip(alpha[:, None] * o_i, S24_MIN, S24_MAX)
            u_ij = np.clip(p_ij @ v_tile, S21_MIN, S21_MAX)
            d_mat = np.clip((e2[:, None] * u_ij + 64) >> 7, S24_MIN, S24_MAX)
            b_mat = np.clip(c_mat + d_mat, S24_MIN, S24_MAX)

            r_i = np.where(l_new > 0, np.minimum((1 << 22) // np.maximum(l_new, 1), U16_MAX), 0)
            rb_prod = np.clip(r_i[:, None] * b_mat, S40_MIN, S40_MAX)
            o_new = np.clip((rb_prod + (1 << 21)) >> 22, -QMAX_S8, QMAX_S8)

            m_i, l_i, o_i = m_new, l_new, o_new

        o_out[r_start:r_end] = o_i

    return o_out.astype(np.int8)


@dataclass
class StepTelemetry:
    is_decode: bool
    past_len: int
    new_len: int
    n_heads: int
    total_cycles: int
    kv_wr_cycles: int
    dma_rd_cycles: int
    compute_cycles: int
    o_wr_cycles: int
    sdram_rd_bytes: int
    sdram_wr_bytes: int
    bit_errors_vs_golden: int


class ModelSimCosimBridge:
    """Persistent headless ModelSim bridge driving accel_top + SDRAM KV-Cache."""

    def __init__(self, scale_en: bool = True, verify_golden: bool = True):
        self.scale_en = scale_en
        self.verify_golden = verify_golden
        self.proc = None
        self.req_id = 0
        self.history: List[StepTelemetry] = []
        self._gold_k_cache = {}
        self._gold_v_cache = {}

    def start(self):
        if self.proc is not None:
            return
        os.makedirs(SIM_DIR, exist_ok=True)
        for fname in ("cosim_req.txt", "cosim_ack.txt", "cosim_qkv_in.hex", "cosim_o_out.hex"):
            fpath = os.path.join(SIM_DIR, fname)
            if os.path.exists(fpath):
                os.remove(fpath)

        do_path = COSIM_DO.replace("\\", "/")
        log_file = open(os.path.join(SIM_DIR, "vsim_cosim.log"), "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [VSIM_EXE, "-c", "-do", do_path],
            cwd=SIM_DIR,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        self._wait_for_ack(expected_req_id=0, sentinel="READY", timeout_s=30.0)

    def _wait_for_ack(self, expected_req_id: int, sentinel: str, timeout_s: float = 90.0) -> List[int]:
        ack_path = os.path.join(SIM_DIR, "cosim_ack.txt")
        t0 = time.time()
        while (time.time() - t0) < timeout_s:
            if self.proc is not None and self.proc.poll() is not None:
                log_p = os.path.join(SIM_DIR, "vsim_cosim.log")
                tail = open(log_p, "r", encoding="utf-8", errors="ignore").read()[-1500:] if os.path.exists(log_p) else ""
                raise RuntimeError(f"ModelSim exited prematurely:\n{tail}")
            if os.path.exists(ack_path):
                try:
                    with open(ack_path, "r", encoding="ascii") as f_ack:
                        lines = [ln.strip() for ln in f_ack if ln.strip()]
                    if len(lines) >= 2 and lines[1] == sentinel:
                        nums = [int(x) for x in lines[0].split()]
                        if len(nums) == 8 and nums[0] == expected_req_id:
                            return nums
                except (OSError, ValueError):
                    pass
            time.sleep(0.005)
        raise TimeoutError(f"Timed out waiting for ModelSim ack req_id={expected_req_id} ({sentinel})")

    def reset_kv_cache(self):
        self._gold_k_cache.clear()
        self._gold_v_cache.clear()

    def run_attention_step(
        self,
        q_new_fp: np.ndarray,
        k_new_fp: np.ndarray,
        v_new_fp: np.ndarray,
        past_len: int,
        is_decode: bool,
    ) -> Tuple[np.ndarray, StepTelemetry]:
        """
        Execute one multi-head Prefill or Decode step on RTL + SDRAM.
          - q_new_fp, k_new_fp, v_new_fp: shape (n_head, new_len, 64) float32
          - Returns (o_fp32 [n_head, out_rows, 64], StepTelemetry)
        """
        if self.proc is None:
            self.start()

        n_heads, new_len, d_head = q_new_fp.shape
        assert d_head == 64, f"Expected d_head=64, got {d_head}"
        if is_decode:
            assert new_len == 1, f"Decode expects new_len=1, got {new_len}"

        q_s8 = quant_s2_5(q_new_fp)
        k_s8 = quant_s2_5(k_new_fp)
        v_s8 = quant_s2_5(v_new_fp)

        req_tmp = os.path.join(SIM_DIR, "cosim_req.tmp")
        req_path = os.path.join(SIM_DIR, "cosim_req.txt")
        in_path = os.path.join(SIM_DIR, "cosim_qkv_in.hex")
        out_path = os.path.join(SIM_DIR, "cosim_o_out.hex")

        with open(in_path, "w", encoding="ascii") as f_in:
            for h in range(n_heads):
                for t in range(new_len):
                    for c in range(4):
                        qb = q_s8[h, t, c * 16 : (c + 1) * 16].view(np.uint8)[::-1].tobytes().hex()
                        kb = k_s8[h, t, c * 16 : (c + 1) * 16].view(np.uint8)[::-1].tobytes().hex()
                        vb = v_s8[h, t, c * 16 : (c + 1) * 16].view(np.uint8)[::-1].tobytes().hex()
                        f_in.write(f"{qb} {kb} {vb}\n")

        self.req_id += 1
        with open(req_tmp, "w", encoding="ascii") as f_req:
            f_req.write(
                f"{self.req_id} {n_heads} {1 if is_decode else 0} "
                f"{1 if self.scale_en else 0} {past_len} {new_len}\n"
            )
        os.replace(req_tmp, req_path)

        nums = self._wait_for_ack(expected_req_id=self.req_id, sentinel="DONE")
        _, tot_c, kv_c, rd_c, cmp_c, owr_c, rd_b, wr_b = nums

        out_rows = 1 if is_decode else new_len
        o_rtl_s8 = np.zeros((n_heads, out_rows, 64), dtype=np.int8)
        with open(out_path, "r", encoding="ascii") as f_out:
            lines = [ln.strip() for ln in f_out if ln.strip()]

        idx = 0
        for h in range(n_heads):
            for r in range(out_rows):
                for c in range(4):
                    raw_u8 = np.frombuffer(bytes.fromhex(lines[idx]), dtype=np.uint8)[::-1]
                    o_rtl_s8[h, r, c * 16 : (c + 1) * 16] = raw_u8.view(np.int8)
                    idx += 1

        bit_errs = 0
        if self.verify_golden:
            if past_len == 0:
                self._gold_k_cache.clear()
                self._gold_v_cache.clear()
            for h in range(n_heads):
                if h not in self._gold_k_cache:
                    self._gold_k_cache[h] = k_s8[h].copy()
                    self._gold_v_cache[h] = v_s8[h].copy()
                else:
                    self._gold_k_cache[h] = np.concatenate([self._gold_k_cache[h], k_s8[h]], axis=0)
                    self._gold_v_cache[h] = np.concatenate([self._gold_v_cache[h], v_s8[h]], axis=0)

                o_gold = golden_tiled_flash_attn_head(
                    q_s8[h],
                    self._gold_k_cache[h],
                    self._gold_v_cache[h],
                    past_len=past_len,
                    scale_en=self.scale_en,
                )
                bit_errs += int(np.sum(o_rtl_s8[h] != o_gold))

        telem = StepTelemetry(
            is_decode=is_decode,
            past_len=past_len,
            new_len=new_len,
            n_heads=n_heads,
            total_cycles=tot_c,
            kv_wr_cycles=kv_c,
            dma_rd_cycles=rd_c,
            compute_cycles=cmp_c,
            o_wr_cycles=owr_c,
            sdram_rd_bytes=rd_b,
            sdram_wr_bytes=wr_b,
            bit_errors_vs_golden=bit_errs,
        )
        self.history.append(telem)
        return dequant_s2_5(o_rtl_s8), telem

    def close(self):
        if self.proc is not None:
            try:
                req_tmp = os.path.join(SIM_DIR, "cosim_req.tmp")
                req_path = os.path.join(SIM_DIR, "cosim_req.txt")
                with open(req_tmp, "w", encoding="ascii") as f_req:
                    f_req.write("-1 0 0 0 0 0\n")
                os.replace(req_tmp, req_path)
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            finally:
                self.proc = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
