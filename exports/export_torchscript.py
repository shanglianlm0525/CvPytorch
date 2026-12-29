import torch

if __package__:
    from .common import parser, prepare
else:
    from common import parser, prepare


def export_torchscript(opt):
    model, image = prepare(opt)
    output = opt.output or opt.weights.with_suffix(".torchscript")
    with torch.no_grad():
        traced = torch.jit.trace(model, image)
        traced.save(str(output))
    return output


if __name__ == "__main__":
    print(export_torchscript(parser().parse_args()))
