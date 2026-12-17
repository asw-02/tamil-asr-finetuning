"""PCM clipping statistics for normalized Tamil audio."""
import math


def stats(x):
    top = (x == 32767) | (x == -32768)
    flat = top[2:] & (x[:-2] == x[1:-1]) & (x[1:-1] == x[2:])
    power = (x.astype(float) ** 2).mean() / 32768 ** 2
    return dict(rail=int(top.sum()), flat=int(flat.sum()),
                peak=max(abs(int(x.min())), abs(int(x.max()))),
                rms=round(10 * math.log10(max(1.e-12, power)), 3))
