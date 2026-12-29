from inspect import signature

import torch

if __package__:
    from .common import parser, prepare
else:
    from common import parser, prepare


def export_onnx(opt):
    import onnx

    model, image = prepare(opt)
    output = opt.output or opt.weights.with_suffix(".onnx")
    with torch.no_grad():
        prediction = model(image)
        tensors = (prediction,) if isinstance(prediction, torch.Tensor) else tuple(prediction)
        names = [f"output_{index}" for index in range(len(tensors))]
        dynamic_axes = {"images": {0: "batch"}, **{name: {0: "batch"} for name in names}} if opt.dynamic else None
        exporter_options = {"dynamo": False} if "dynamo" in signature(torch.onnx.export).parameters else {}
        torch.onnx.export(model, image, str(output), opset_version=17, **exporter_options,
                          input_names=["images"], output_names=names, dynamic_axes=dynamic_axes)
    onnx.checker.check_model(str(output))
    return output


if __name__ == "__main__":
    options = parser()
    options.add_argument("--dynamic", action="store_true", help="Export with a dynamic batch axis")
    print(export_onnx(options.parse_args()))
