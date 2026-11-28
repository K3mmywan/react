import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def reorder_vertex_element(vertex, order):
    if len(vertex.data) != order.shape[0]:
        raise ValueError(
            f"Morton order length {order.shape[0]} does not match PLY vertex count {len(vertex.data)}"
        )
    return PlyElement.describe(vertex.data[order], vertex.name)


def main():
    parser = argparse.ArgumentParser(
        description="Reorder a Gaussian point_cloud.ply using a Morton order .npy file."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--order", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="Write ASCII PLY. By default, preserve binary little-endian output.",
    )
    args = parser.parse_args()

    ply = PlyData.read(args.input)
    order = np.load(args.order).astype(np.int64, copy=False)

    elements = []
    for element in ply.elements:
        if element.name == "vertex":
            elements.append(reorder_vertex_element(element, order))
        else:
            elements.append(element)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    PlyData(
        elements,
        text=args.ascii,
        byte_order="<" if not args.ascii else "=",
        comments=ply.comments,
        obj_info=ply.obj_info,
    ).write(args.output)

    print(f"input: {args.input}")
    print(f"order: {args.order}")
    print(f"output: {args.output}")
    print(f"vertices: {order.shape[0]}")


if __name__ == "__main__":
    main()
