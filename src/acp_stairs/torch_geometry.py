import torch


def quat_matrix(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).reshape(*q.shape[:-1], 3, 3)


def yaw_matrix(q):
    w, x, y, z = q.unbind(-1)
    angle = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    c, s = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([c, -s, zero, s, c, zero, zero, zero, one], -1).reshape(-1, 3, 3)


def local(points, base, yaw):
    return (points-base[:, None]) @ yaw


def height_field(xy, stairs):
    """Exact upward surface of the same solid boxes used by Genesis."""
    result = torch.zeros_like(xy[..., 0])
    for i in range(stairs["count"]):
        start = stairs["start_x"]+i*stairs["run"]
        depth = stairs["run"]+(stairs["landing"] if i == stairs["count"]-1 else 0.)
        inside = (xy[..., 0] >= start) & (xy[..., 0] <= start+depth) & (xy[..., 1].abs() <= stairs["width"]/2)
        result = torch.where(inside, torch.full_like(result, (i+1)*stairs["rise"]), result)
    return result
