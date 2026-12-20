"""Optional single-launch implementation for Jev CUDA reductions."""

from functools import lru_cache


@lru_cache(maxsize=1)
def get_row_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _row_kernel(
        X,
        Y,
        row_stride,
        inner_rows,
        outer_stride,
        col_stride,
        WIDTH: tl.constexpr,
        LANES: tl.constexpr,
        X_DIM: tl.constexpr,
        VECTOR: tl.constexpr,
        FACTOR: tl.constexpr,
    ):
        row = tl.program_id(0)
        x = X + (row // inner_rows) * outer_stride + (row % inner_rows) * row_stride
        lane = tl.arange(0, LANES)
        a = tl.full((LANES,), 0, tl.float32)
        b = tl.full((LANES,), 0, tl.float32)
        c = tl.full((LANES,), 0, tl.float32)
        d = tl.full((LANES,), 0, tl.float32)
        step: tl.constexpr = 1 if VECTOR else LANES
        # The four independent registers and their final left fold match ATen's vt0=4.
        for group in tl.static_range(triton.cdiv(WIDTH, 4 * LANES)):
            if VECTOR:
                idx = (group * LANES + lane) * 4
            else:
                idx = group * 4 * LANES + lane
            a += tl.load(x + idx * col_stride, mask=idx < WIDTH, other=0).to(tl.float32)
            b += tl.load(x + (idx + step) * col_stride, mask=idx + step < WIDTH, other=0).to(
                tl.float32
            )
            c += tl.load(
                x + (idx + 2 * step) * col_stride, mask=idx + 2 * step < WIDTH, other=0
            ).to(tl.float32)
            d += tl.load(
                x + (idx + 3 * step) * col_stride, mask=idx + 3 * step < WIDTH, other=0
            ).to(tl.float32)
        value = ((a + b) + c) + d
        # Block-y peers, then high x lanes, then adjacent x pairs within one warp.
        for i in tl.static_range((LANES // X_DIM).bit_length() - 1):
            value += tl.gather(value, lane ^ (LANES >> (i + 1)), axis=0)
        for i in tl.static_range(max(X_DIM.bit_length() - 6, 0)):
            value += tl.gather(value, lane ^ (X_DIM >> (i + 1)), axis=0)
        for i in tl.static_range(min(X_DIM.bit_length() - 1, 5)):
            value += tl.gather(value, lane ^ (1 << i), axis=0)
        tl.store(Y + row + lane, value * FACTOR, mask=lane == 0)

    return _row_kernel
