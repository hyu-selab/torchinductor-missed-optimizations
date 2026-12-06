"""Process-local interventions for the installed Inductor post-grad add+mm rule."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


def _target_entries():
    from torch._inductor.fx_passes import post_grad
    from torch._inductor.pattern_matcher import GraphPatternEntry

    owner = post_grad.pass_patterns[2]
    entries = {}
    for registered in owner.patterns.values():
        for entry in registered:
            if isinstance(entry, GraphPatternEntry) and entry.handler is post_grad.addmm:
                if entry.extra_check is not post_grad.is_valid_addmm_fusion:
                    raise RuntimeError('Unexpected guard for the installed addmm rule')
                entries[id(entry)] = entry
    if len(entries) != 2:
        raise RuntimeError(f'Expected both add/mm operand orderings, found {len(entries)}')
    return owner, list(entries.values())


@contextmanager
def disable_target():
    """Only block both orientations of post_grad.addmm, until context exit."""
    _, entries = _target_entries()
    with ExitStack() as stack:
        for entry in entries:
            stack.enter_context(patch.object(entry, 'extra_check', lambda match: False))
        yield


@contextmanager
def observe_target(emit, off=False):
    """Wrap real matcher calls and graph rewrites for the untimed trace only."""
    from torch._inductor import pattern_matcher as pm
    from torch._inductor.fx_passes import post_grad

    owner, entries = _target_entries()
    def trace_pattern(match_fn, label):
        def run(node):
            result = match_fn(node)
            emit('structural_match', pattern=label, node=node.format_node(),
                 inputs=[n.format_node() for n in node.all_input_nodes],
                 matched=pm.is_match(result), detail=str(result))
            return result
        return run

    def trace_guard(guard, label):
        def run(match):
            accepted = guard(match)
            emit('guard', pattern=label, original=bool(accepted), returned=False if off else bool(accepted),
                 output_users=[n.format_node() for n in match.output_node().users])
            return False if off else accepted
        return run

    def trace_handler(handler, label):
        def run(match, *args, **kwargs):
            graph = match.ctx.graph
            before = str(graph)
            result = handler(match, *args, **kwargs)
            emit('target_handler_return', pattern=label, before=before, after=str(graph))
            return result
        return run

    def trace_apply(apply):
        def run(entry, match, graph, node):
            handler = getattr(entry, 'handler', None)
            emit('entry_apply', kind=type(entry).__name__,
                 name=getattr(handler, '__qualname__', getattr(entry, 'pattern_name', None)),
                 pattern=repr(entry.pattern), node=node.format_node())
            return apply(entry, match, graph, node)
        return run

    old_apply = owner.apply
    def trace_pass(graph_or_module):
        graph = getattr(graph_or_module, 'graph', graph_or_module)
        before = str(graph)
        count = old_apply(graph_or_module)
        emit('post_grad_pass_2', before=before, after=str(graph), count=count)
        return count

    with ExitStack() as stack:
        stack.enter_context(patch.object(owner, 'apply', trace_pass))
        for kind in (pm.ReplacementPatternEntry, pm.GraphPatternEntry, pm.LoweringPatternEntry):
            stack.enter_context(patch.object(kind, 'apply', trace_apply(kind.apply)))
        for entry in entries:
            label = repr(entry.pattern)
            emit('registration', pattern=label, guard=entry.extra_check.__qualname__,
                 handler=entry.handler.__qualname__, keys=[str(key) for key, members in owner.patterns.items()
                                                          if any(e is entry for e in members)])
            stack.enter_context(patch.object(entry.pattern, 'match', trace_pattern(entry.pattern.match, label)))
            stack.enter_context(patch.object(entry, 'extra_check', trace_guard(entry.extra_check, label)))
            stack.enter_context(patch.object(entry, 'handler', trace_handler(entry.handler, label)))
        yield
