from src.binidx import MMapIndexedDataset

from argparse import ArgumentParser, SUPPRESS
parser = ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--ctxlen", type=int, required=True)
args = parser.parse_args()

def is_prime(n):
    if n <= 1:
        return False
    if n <= 3:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True

print(f"### Loading {args.dataset}")
data = MMapIndexedDataset(args.dataset)
data_len = len(data)
data_size = len(data._bin_buffer) // data._index._dtype_size

print(f"\n### {args.dataset}.bin/idx has {data_size} tokens, {data_len} items. Dtype {data._index.dtype}")

n_chunk = int(data_size // args.ctxlen) - 1
for i in range(n_chunk, 0, -1):
    if i % 3 == 2:
        if is_prime(i):
            print(f"\n### magic_prime = {i} (for ctxlen {args.ctxlen})")
            print(f'\n--my_exit_tokens {data_size} --magic_prime {i} --ctx_len {args.ctxlen}\n')
            exit(0)