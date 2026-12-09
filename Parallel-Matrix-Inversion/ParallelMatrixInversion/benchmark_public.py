"""Download public Matrix Market archives, benchmark the four Release executables."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import re
import subprocess
import tarfile
from urllib.parse import urlparse
from urllib.request import urlretrieve


def convert(archive, destination, limit):
    with tarfile.open(archive, 'r:*') as bundle:
        matrices = [item for item in bundle.getmembers() if item.isfile()
                    and Path(item.name).name == archive.name.removesuffix('.tar.gz') + '.mtx']
        if len(matrices) != 1:
            raise ValueError('Expected one matrix with the archive basename')
        with bundle.extractfile(matrices[0]) as stream:
            header = stream.readline().decode('ascii').lower().split()
            if (header[:3] != ['%%matrixmarket', 'matrix', 'coordinate']
                    or len(header) != 5 or header[3] not in {'real', 'integer'}
                    or header[4] not in {'general', 'symmetric'}):
                raise ValueError('Expected a real or integer coordinate matrix')
            lines = (line.split() for line in stream if line.strip() and not line.startswith(b'%'))
            rows, cols, entries = map(int, next(lines))
            if rows != cols or not 1 <= rows <= limit:
                raise ValueError(f'Matrix {rows} x {cols} exceeds the supported range 1-{limit} or is not square')
            matrix = [[0.0] * cols for _ in range(rows)]
            count = 0
            for record in lines:
                i, j = (int(index) - 1 for index in record[:2])
                if not (0 <= i < rows and 0 <= j < cols):
                    raise ValueError('Matrix coordinate out of range')
                value = float(record[2])
                matrix[i][j] += value
                if header[4] == 'symmetric' and i != j:
                    matrix[j][i] += value
                count += 1
            if count != entries:
                raise ValueError(f'Expected {entries} entries, read {count}')
    with destination.open('w', encoding='ascii') as output:
        print(rows, file=output)
        for row in matrix:
            print(' '.join(format(value, '.17g') for value in row), file=output)
    return rows


def benchmark(args, identifier, dataset, size, writer, logs):
    commands = [
        ('Sequential', 1, [str(args.bin / 'SequentialInversion.exe'), str(dataset)]),
        ('CUDA', '', [str(args.bin / 'CudaTestRun.exe'), str(dataset)]),
    ]
    for workers in args.workers:
        commands.extend([
            ('OpenMP', workers, [str(args.bin / 'OpenMPInversion.exe'), str(dataset), '1', str(workers)]),
            ('MPI', workers, [args.mpiexec, '-n', str(workers), str(args.bin / 'MPIInversion.exe'), str(dataset)]),
        ])
    for method, workers, command in commands:
        for trial in range(1, args.trials + 1):
            seconds = ''
            try:
                result = subprocess.run(command, capture_output=True, text=True, errors='replace',
                                        timeout=args.timeout, cwd=args.bin)
                output = result.stdout + result.stderr
                match = re.search(r'(?:Execution Time|Sequential Time|Average OpenMP time)\s*:\s*([\d.eE+-]+)', output, re.I)
                if match:
                    seconds = match[1]
                passed = re.search(r'(?:Validation|Verification)\s*:\s*PASSED', output, re.I)
                status = 'PASSED' if result.returncode == 0 and passed and match else f'FAILED (exit {result.returncode})'
            except (OSError, subprocess.TimeoutExpired) as error:
                status, output = type(error).__name__, str(error)
            with logs.open('a', encoding='utf-8') as log:
                print(f'\n{identifier} {method} workers={workers} trial={trial}\n{output}', file=log)
            writer.writerow([identifier, size, method, workers, trial, seconds, status])
            print(identifier, method, workers, trial, seconds, status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path)
    source.add_argument('--manifest', type=Path, help='CSV with id and url columns; URL points to your GitHub archive')
    parser.add_argument('--bin', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--workers', nargs='+', type=int, default=[4])
    parser.add_argument('--timeout', type=int, default=300)
    parser.add_argument('--limit', type=int, default=2048)
    parser.add_argument('--plots', action='store_true', help='Requires matplotlib')
    args = parser.parse_args()
    args.bin, args.out = args.bin.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.archive:
        datasets = [(args.archive.name.removesuffix('.tar.gz'), args.archive.resolve(), None)]
    else:
        with args.manifest.open(encoding='utf-8-sig', newline='') as source_file:
            datasets = []
            for record in csv.DictReader(source_file):
                identifier = record['id']
                if not re.fullmatch(r'[\w.-]+', identifier) or identifier in {'.', '..'}:
                    raise ValueError(f'Invalid dataset ID: {identifier}')
                url = record['url']
                name = Path(urlparse(url).path).name
                if not name.endswith('.tar.gz'):
                    raise ValueError(f'Expected a tar.gz archive URL: {url}')
                target = args.out / identifier
                target.mkdir()
                datasets.append((identifier, target / name, url))
    with (args.out / 'results.csv').open('w', newline='', encoding='utf-8') as result_file:
        writer = csv.writer(result_file)
        writer.writerow(['dataset', 'size', 'method', 'workers', 'trial', 'seconds', 'status'])
        for identifier, archive, url in datasets:
            try:
                if url:
                    urlretrieve(url, archive)
                text_input = args.out / f'{identifier}_dense.txt'
                size = convert(archive, text_input, args.limit)
            except (OSError, ValueError, IndexError, StopIteration, tarfile.TarError) as error:
                writer.writerow([identifier, '', '', '', '', '', f'INPUT ERROR: {error}'])
                result_file.flush()
                continue
            benchmark(args, identifier, text_input, size, writer, args.out / 'console.log')
            result_file.flush()

    if args.plots:
        plot_results(args.out)


def plot_results(out):
    from collections import defaultdict
    import matplotlib.pyplot as plt

    samples = defaultdict(list)
    with (out / 'results.csv').open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            if row['status'] == 'PASSED' and float(row['seconds']) > 0:
                key = (row['dataset'], int(row['size']), row['method'], row['workers'])
                samples[key].append(float(row['seconds']))
    for metric in ('runtime', 'speedup'):
        series = defaultdict(list)
        for (dataset, size, method, workers), times in samples.items():
            value = mean(times)
            if metric == 'speedup':
                baseline = samples.get((dataset, size, 'Sequential', '1'))
                if method == 'Sequential' or not baseline:
                    continue
                value = mean(baseline) / value
            series[f'{method} {workers}'.strip()].append((size, value))
        if not series:
            continue
        fig, axis = plt.subplots()
        for name, points in series.items():
            sizes, values = zip(*sorted(points))
            axis.scatter(sizes, values, label=name, s=12)
        axis.set_xlabel('Matrix order')
        axis.set_ylabel('Seconds' if metric == 'runtime' else 'Speedup vs Sequential')
        if metric == 'runtime':
            axis.set_yscale('log')
        else:
            axis.axhline(1, color='gray', linewidth=1)
        axis.legend()
        fig.tight_layout()
        fig.savefig(out / f'{metric}.png', dpi=160)
        plt.close(fig)


if __name__ == '__main__':
    main()

