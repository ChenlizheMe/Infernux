"""Source records retain declarations through every statement-suite boundary."""
import pytest

from infernux._compiler.source_metadata import compute_source_records, embed_compute_sources


@pytest.mark.parametrize('suite', [
    'if False:\n{body}',
    'while False:\n{body}',
    'for item in ():\n{body}',
    'with resource:\n{body}',
    'try:\n    pass\nexcept Exception:\n{body}',
    'try:\n    pass\nexcept* Exception:\n{body}',
    'try:\n    pass\nfinally:\n{body}',
    'match value:\n    case _:\n{nested_body}',
])
def test_gpu_declarations_inside_statement_suites_preserve_exact_source(suite):
    declaration = '@gpu.kernel\ndef selected(values):\n    values[0] = 2\n'
    block = ''.join('    ' + line for line in declaration.splitlines(keepends=True))
    source = 'from infernux import compute as gpu\n' + suite.format(
        body=block, nested_body=''.join('    ' + line for line in block.splitlines(keepends=True)))
    records = compute_source_records(source)
    assert len(records) == 1
    (name, code_line), (text, first_line) = next(iter(records.items()))
    assert name == 'selected'
    assert code_line == first_line
    assert text.lstrip().startswith('@gpu.kernel')
    assert text.endswith('values[0] = 2\n')
    assert source.splitlines()[first_line - 1].lstrip() == '@gpu.kernel'


def test_nested_async_class_scopes_parenthesized_decorators_and_work_items():
    source = '''import infernux.compute as gpu
class Outer:
    def factory(self):
        try:
            pass
        except Exception:
            class Handler:
                @(
                    gpu.function
                )
                async def selected(value):
                    return value

def host_work(values):
    i = compute.index(values)
    values[i] = 1
'''
    records = compute_source_records(source)
    assert tuple(records) == (('Outer.factory.<locals>.Handler.selected', 9),)
    assert records[next(iter(records))][0].lstrip().startswith('@(')
    assert records[next(iter(records))][1] == 8
    with_work = compute_source_records(source, include_work_items=True)
    assert set(with_work) == {('Outer.factory.<locals>.Handler.selected', 9), ('host_work', 14)}
    # Embedded metadata is idempotent and keeps the accepted declaration's range.
    cooked = embed_compute_sources(source, include_work_items=True)
    assert compute_source_records(cooked, include_work_items=True) == with_work
    assert embed_compute_sources(cooked, include_work_items=True) == cooked
