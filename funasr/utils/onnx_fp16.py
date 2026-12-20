"""Convert encoder-decoder ONNX models while keeping the public input and output types."""

from collections import Counter

import onnx
from onnxconverter_common import float16


def walk(graph):
    """Visit nodes in the graph and its control-flow branches."""
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from walk(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    yield from walk(child)


def convert(model):
    """Keep explicit casts to float and layer normalization powers in FP32."""
    source = onnx.ModelProto()
    source.CopyFrom(model)
    nodes = list(walk(source.graph))
    names = Counter(node.name for node in nodes if node.name)
    blocked = []
    for index, node in enumerate(nodes):
        if node.domain not in ("", "ai.onnx") or node.op_type != "Cast":
            continue
        if not any(a.name == "to" and a.i == onnx.TensorProto.FLOAT for a in node.attribute):
            continue
        # The converter's node block list is global, including child graphs.
        if not node.name or names[node.name] != 1:
            name = f"preserve_float_cast_{index}"
            while name in names:
                name += "_"
            node.name = name
            names[name] = 1
        blocked.append(node.name)

    result = float16.convert_float_to_float16(
        source,
        keep_io_types=True,
        node_block_list=blocked,
        op_block_list=[*float16.DEFAULT_OP_BLOCK_LIST, "Pow"],
    )
    onnx.checker.check_model(result, full_check=True)
    return result
