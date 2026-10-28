import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '__pycache__', '.venv', 'venv', 'artifacts', 'outputs', 'build', 'dist'}


def main():
    failures = []
    counts = {'python': 0, 'json': 0, 'markdown': 0, 'links': 0, 'native_sources': 0}
    files = [p for p in ROOT.rglob('*') if p.is_file() and not SKIP.intersection(p.relative_to(ROOT).parts)]
    for path in files:
        rel = path.relative_to(ROOT)
        if path.suffix not in {'.py', '.json', '.md', '.yml', '.yaml'}:
            continue
        try:
            source = path.read_text(encoding='utf-8')
            if path.suffix == '.py':
                tree = ast.parse(source, filename=str(rel))
                if rel.parts[:2] == ('hcu_quant_plugin', 'kernels'):
                    for node in ast.walk(tree):
                        modules = ([node.module or ''] if isinstance(node, ast.ImportFrom)
                                   else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
                        for module in modules:
                            if module.split('.')[0] in {'deepinfer', 'sglang', 'vllm', 'integrations'} or module.startswith(('hcu_adapter.bridges', 'hcu_quant_plugin.integrations')):
                                failures.append(f'{rel}:{node.lineno}: kernel imports framework glue {module}')
                    for node in tree.body:
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {'install', '_install'}:
                            failures.append(f'{rel}:{node.lineno}: kernel installs framework bindings')
                counts['python'] += 1
            elif path.suffix == '.json':
                json.loads(source)
                counts['json'] += 1
            elif path.suffix == '.md':
                counts['markdown'] += 1
                for number, line in enumerate(source.splitlines(), 1):
                    if line != line.rstrip():
                        failures.append(f'{rel}:{number}: trailing whitespace')
                prose = re.sub(r'```.*?```', '', source, flags=re.S)
                for target in re.findall(r'\[[^\]\n]+\]\(([^)\n]+)\)', prose):
                    url = urlsplit(target.strip().strip('<>'))
                    if url.scheme or url.netloc or not url.path:
                        continue
                    destination = (path.parent / unquote(url.path)).resolve()
                    if not destination.is_relative_to(ROOT):
                        failures.append(f'{rel}: nonportable link: {target}')
                    elif not destination.exists():
                        failures.append(f'{rel}: missing link: {target}')
                    counts['links'] += 1
        except (OSError, UnicodeError, SyntaxError, ValueError) as error:
            failures.append(f'{rel}: {error}')
    native = ROOT / 'hcu_quant_plugin/kernels/sglang_native_src'
    try:
        manifest = json.loads((native / 'source-manifest.json').read_text())
        for name, expected in manifest['files'].items():
            path = (native / name).resolve()
            if not path.is_relative_to(native) or not path.is_file():
                failures.append(f'native source missing or outside root: {name}')
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                failures.append(f'native source manifest mismatch: {name}')
            counts['native_sources'] += 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        failures.append(f'native manifest: {error}')
    for failure in failures:
        print('FAIL', failure)
    print(json.dumps({'checks': counts, 'failures': len(failures)}, sort_keys=True))
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
