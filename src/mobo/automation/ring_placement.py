"""TC4 环轧换模，仅适用于两根竖直径向辊和两根沿 Y 的轴向辊。"""

from pathlib import Path
import re

import numpy as np


# 原始模板有约 0.0002 mm 的接触舍入误差。
CONTACT_TOLERANCE = 0.001
ROLL_NAMES = ("驱动辊", "芯辊", "上轴向辊", "下轴向辊")


def _record(data, pattern):
    match = re.search(rb"^" + pattern + rb"[ \t]*\r?\n", data, re.MULTILINE)
    if not match:
        raise ValueError(f"TC4 KEY 缺少有效记录 {pattern!r}")
    return match


def _values(data, start, rows, width, lines_per_row=1):
    end = data.find(b"\n", start)
    for _ in range(rows * lines_per_row - 1):
        if end < 0:
            raise ValueError("TC4 KEY 数值块提前结束")
        end = data.find(b"\n", end + 1)
    if end < 0:
        end = len(data)
    values = np.fromstring(data[start:end].decode("ascii"), sep=" ")
    if values.size != rows * width or not np.isfinite(values).all():
        raise ValueError("TC4 KEY 数值块不完整或包含非有限值")
    return values.reshape(rows, width)


def _coordinates(data, header, count):
    points = _values(data, header.end(), count, 4)
    if not np.array_equal(points[:, 0], np.arange(1, count + 1)):
        raise ValueError("TC4 几何点编号不连续")
    return points[:, 1:]


def workpiece(data):
    header = _record(data, rb"RZ\s+1\s+([1-9]\d*)")
    return _coordinates(data, header, int(header[1]))


def grain_sizes(data):
    material = _record(data, rb"MTLGRP\s+1\s+0\s+(\d+)")[1]
    _record(data, rb"GRNDAT\s+" + material + rb"\s+1")
    _record(data, rb"TRANS[^\r\n]* +1")
    cells = int(_record(data, rb"ELMCON\s+1\s+(\d+)\s+8")[1])
    header = _record(data, rb"GRAIN\s+1\s+(\d+)\s+(\d+)[^\r\n]*")
    count, width = int(header[1]), int(header[2])
    if not count or count != cells or width != 16:
        raise ValueError("TC4 晶粒数据与六面体单元数量或分量不匹配")
    values = _values(data, header.end(), count, width + 1, lines_per_row=4)
    if not np.array_equal(values[:, 0], np.arange(1, count + 1)) or np.any(values[:, 2] <= 0):
        raise ValueError("TC4 晶粒尺寸无效或单元编号不连续")
    return values[:, 2]


def roll_profile(data, number):
    token = str(number).encode()
    axis = 2 if number < 4 else 1
    center = _record(data, rb"CNTRAX\s+" + token + rb"\s+([^\r\n]+)")
    values = np.array(center[1].split(), float)
    if not np.allclose(np.abs(values[3:6]), np.eye(3)[axis]):
        raise ValueError(f"轧辊 {number} 轴向不符合 TC4 模板")
    header = _record(data, rb"DIEGEO\s+" + token + rb"\s+1\s+(\d+)\s+\d+")
    points = _coordinates(data, header, int(header[1]))
    radius = np.linalg.norm(np.delete(points - values[:3], axis, axis=1), axis=1)
    # DIEGEO 包含中心线上的辅助点。这些点不属于外辊面。
    shell = radius > 0.01
    stations, index = np.unique(points[shell, axis], return_inverse=True)
    if len(stations) < 2:
        raise ValueError("轧辊截面不足")
    radii = np.zeros_like(stations)
    np.maximum.at(radii, index.ravel(), radius[shell])
    return axis, values[:3], stations, radii


def clearance(points, profile):
    axis, center, stations, radii = profile
    axial = points[:, axis]
    radius = np.linalg.norm(np.delete(points - center, axis, axis=1), axis=1)
    radial_gap = radius - np.interp(axial, stations, radii)
    return np.maximum.reduce([radial_gap, stations[0] - axial, axial - stations[-1]])


def check_placement(points, dies, stage):
    if not np.isfinite(points).all():
        raise ValueError("工件平移后包含非有限坐标")
    failures = []
    gaps = {}
    for number, name in enumerate(ROLL_NAMES, 2):
        gap = clearance(points, roll_profile(dies, number))
        index = int(gap.argmin())
        gaps[name] = float(gap[index])
        if gap[index] < -CONTACT_TOLERANCE:
            failures.append(f"{name}节点 {index + 1} 间隙 {gap[index]:.5f} mm")
    if failures:
        raise ValueError(f"工步 {stage} 固定辊位干涉，停止该工况：" + "，".join(failures))
    return gaps


def check_transfer(source, dies, offset, stage):
    points = workpiece(source) + offset
    gaps = check_placement(points, dies, stage)
    samples = _surface_samples(source, points)
    for number, name in enumerate(ROLL_NAMES, 2):
        distances = clearance(samples, roll_profile(dies, number))
        index = int(distances.argmin())
        gaps[name] = min(gaps[name], float(distances[index]))
        if gaps[name] < -CONTACT_TOLERANCE:
            raise ValueError(
                f"工步 {stage} 固定辊位干涉，{name}表面采样点 {samples[index].round(3)} "
                f"间隙 {gaps[name]:.5f} mm"
            )
    return gaps


def _surface_samples(source, points):
    surface = _surface_faces(source, points)
    midpoints = ((surface + np.roll(surface, 1, axis=1)) / 2).reshape(-1, 3)
    return np.vstack((midpoints, surface.mean(axis=1)))


def _surface_faces(source, points, return_ids=False):
    # 异形辊肩部可能从相邻节点之间穿入，补查六面体的棱和面。
    header = _record(source, rb"ELMCON\s+1\s+(\d+)\s+8")
    cells = _values(source, header.end(), int(header[1]), 9)[:, 1:]
    if not np.all(cells == cells.astype(int)) or cells.min() < 1 or cells.max() > len(points):
        raise ValueError("工件单元引用了无效节点")
    faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
             [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    quads = (cells.astype(int) - 1)[:, faces].reshape(-1, 4)
    _, indices, counts = np.unique(np.sort(quads, axis=1), axis=0, return_index=True, return_counts=True)
    outer = quads[indices[counts == 1]]
    return outer if return_ids else points[outer]


def verify_transfer(previous, exported, template, offset, stage, shifts=None, grain=True):
    source = Path(previous).read_bytes()
    actual = Path(exported).read_bytes()
    target = Path(template).read_bytes()
    _record(actual, rb"CURSIM\s+" + str(stage).encode() + rb"\s+[^\r\n]+")
    expected = workpiece(source) + offset
    if not np.allclose(workpiece(actual), expected, rtol=0, atol=CONTACT_TOLERANCE):
        raise ValueError(f"工步 {stage} 换模后工件坐标与前序工件不一致")
    if shifts:
        pattern = rb"MTLGRP\s+1\s+0\s+(\d+)"
        if _record(actual, pattern)[1] != _record(source, pattern)[1]:
            raise PlacementError("换模后工件材料编号发生变化")
    if grain and not np.allclose(grain_sizes(source), grain_sizes(actual), rtol=1e-6):
        raise ValueError(f"工步 {stage} 未保留前序晶粒尺寸")
    for number in range(2, 6):
        old = roll_profile(target, number)
        new = roll_profile(actual, number)
        if shifts:
            old[1][:] += shifts[number - 2]
        if any(not np.allclose(a, b, rtol=0, atol=CONTACT_TOLERANCE)
               for a, b in zip(old[1:], new[1:], strict=True)):
            raise ValueError(f"工步 {stage} 轧辊 {number} 的位置或辊型发生变化")
    return check_transfer(actual, actual, np.zeros(3), stage)


def verify_contacts(data, expected):
    def records(key):
        header = _record(key, rb"BCCDEF\s+1\s+(\d+)\s+0")
        rows = _values(key, header.end(), int(header[1]), 4)
        return rows[rows[:, 0].argsort()]

    if not np.array_equal(records(data), records(expected)):
        raise PlacementError("回读接触节点与装配方案不符，请检查接触设置和工件网格")


def contact_data(source, dies, offset, shifts):
    """按模板各辊的接触带宽，在新工件外表面重新选择 BCCDEF 节点。"""
    template = workpiece(dies)
    points = workpiece(source) + offset
    ids = np.unique(_surface_faces(source, points, return_ids=True))
    header = _record(dies, rb"BCCDEF\s+1\s+(\d+)\s+0")
    refs = _values(dies, header.end(), int(header[1]), 4)
    if not np.all(refs[:, 1:3] == 0) or not np.isin(refs[:, 3], [-2, -3, -4, -5]).all():
        raise PlacementError("模板包含非轧辊接触约束，不能自动覆盖 BCCDEF")
    contacts = {}
    for j, shift in enumerate(shifts, 2):
        profile = roll_profile(dies, j)
        group = refs[refs[:, 3] == -j, 0].astype(int) - 1
        name = ROLL_NAMES[j - 2]
        if not len(group) or group.min() < 0 or group.max() >= len(template):
            raise PlacementError(f"{name}缺少有效模板接触节点")
        ref = clearance(template[group], profile)
        profile[1][:] += shift
        gaps = clearance(points[ids], profile)
        if gaps.min() > max(0.6, ref.max() + 0.01):
            raise PlacementError(f"{name}最近表面节点间隙 {gaps.min():.4f} mm 过大，请检查工件网格与辊型")
        for node in ids[gaps <= gaps.min() + np.ptp(ref) + CONTACT_TOLERANCE]:
            if node in contacts:
                raise PlacementError(f"工件节点 {node + 1} 同时接触多个轧辊，请核对壁厚和辊距")
            contacts[node] = j
    rows = "".join(f"{i+1:8d}{0:8d}{0:8d}{-j:8d}\n" for i, j in sorted(contacts.items()))
    return f"BCCDEF  {1:6d}{len(contacts):8d}{0:8d}\n" + rows


def aligned_offset(source, target):
    def midpoint(data):
        pts = workpiece(data)
        return (pts.max(0) + pts.min(0)) / 2

    return (midpoint(target) - midpoint(source)).tolist()


def save_preview(data, path):
    """沿 X=0 切取回读网格和辊型。"""
    faces = _surface_faces(data, workpiece(data))
    lines = []
    for face in faces[(faces[:, :, 0].min(1) <= 0) & (faces[:, :, 0].max(1) > 0)]:
        other = np.roll(face, 1, axis=0)
        mask = (face[:, 0] > 0) != (other[:, 0] > 0)
        a, b = face[mask], other[mask]
        section = a - (b - a) * a[:, :1] / (b - a)[:, :1]
        lines.append((section[:, 1:], "#db7116", "none"))
    for i, color in enumerate(["#6084ac", "#24aa9d", "#9980cd", "#9980cd"], 2):
        axis, center, z, r = roll_profile(data, i)
        span = center[3 - axis] + np.r_[r, -r[::-1]]
        profile = np.column_stack((span, np.r_[z, z[::-1]]))
        lines.append((profile if axis == 2 else profile[:, ::-1], color, color))
    pts = np.vstack([line for line, _, _ in lines])
    x, y = pts.min(0)
    w, h = np.ptp(pts, axis=0)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x-20} {-y-h-20} {w+40} {h+40}">']
    for line, stroke, fill in lines:
        coords = " ".join(f"{u:.4f},{-v:.4f}" for u, v in line)
        svg.append(f'<polyline points="{coords}" stroke="{stroke}" fill="{fill}" stroke-width="3"/>')
    path.write_text("".join(svg) + "</svg>", encoding="utf8")

class PlacementError(ValueError):
    """当前工况不能安全进入求解。"""


def _envelope(profile, low, high):
    # 分段线性半径在截面端点或区间内的辊肩处取最大值。
    _, _, z, r = profile
    peak = np.maximum(np.interp(low, z, r), np.interp(high, z, r))
    for i in np.flatnonzero((r[1:-1] >= r[:-2]) & (r[1:-1] >= r[2:])) + 1:
        peak = np.where((low <= z[i]) & (z[i] <= high), np.maximum(peak, r[i]), peak)
    return peak


def _bisect(tri):
    # 沿最长边平分候选三角形，逐步收紧保守包围盒。
    lengths = np.sum((tri - np.roll(tri, -1, axis=1)) ** 2, axis=2)
    order = (lengths.argmax(axis=1)[:, None] + np.arange(3)) % 3
    a, b, c = tri[np.arange(len(tri))[:, None], order].transpose(1, 0, 2)
    mid = (a + b) / 2
    return np.concatenate([np.stack([a, mid, c], 1), np.stack([b, mid, c], 1)])


def _limits(tri, profile):
    low, high = tri.min(1), tri.max(1)
    z = profile[2]
    r = _envelope(profile, low[:, 2], high[:, 2])
    x = np.maximum(0, np.maximum(low[:, 0], -high[:, 0]))
    valid = (high[:, 2] >= z[0]) & (low[:, 2] <= z[-1]) & (x <= r)
    extent = np.sqrt(np.maximum(0, r*r - x*x))
    lower = low[:, 1] - extent
    upper = high[:, 1] + extent
    if tri.shape[1] > 1:
        # 圆截面的切线给出三角形进给方向的保守界，避免曲面附近过度细分。
        x0 = np.clip(tri[:, :, 0].mean(1), -0.9999 * r, 0.9999 * r)
        tangent = (r[:, None] ** 2 - x0[:, None] * tri[:, :, 0]) / np.sqrt(r*r - x0*x0)[:, None]
        lower = np.maximum(lower, (tri[:, :, 1] - tangent).min(1))
        upper = np.minimum(upper, (tri[:, :, 1] + tangent).max(1))
    return valid, lower, upper


def _contact(tri, profile, inner, name):
    # 局部坐标第二列为进给轴。芯辊从孔中心向 +Y 进给，其他辊从外侧靠近。
    best = np.inf if inner else -np.inf
    for _ in range(36):
        valid, low, high = _limits(tri, profile)
        if inner:
            valid &= high >= 0
        if not valid.any():
            break
        bound = low[valid].min() if inner else high[valid].max()
        vertices = tri[valid].reshape(-1, 1, 3)
        ok, a, b = _limits(vertices, profile)
        if inner:
            best = min(best, a[ok & (b >= 0)].min(initial=np.inf))
        else:
            best = max(best, b[ok].max(initial=-np.inf))
        if abs(bound - best) <= 0.01:
            return float(bound)
        active = valid & ((low < best) if inner else (high > best))
        if active.sum() > 150000:
            raise PlacementError(f"{name}接触位置尚差 {abs(bound-best):.4f} mm 未收敛，请核对辊型及表面网格")
        tri = _bisect(tri[active])
    raise PlacementError(f"{name}在指定方向无法确定接触位置，请检查辊长、环件位置及网格")


def _fit_roll(surface, profile, number, origin):
    axis, center, _, _ = profile
    name = ROLL_NAMES[number - 2]
    direction = 1 if number != 5 else -1
    move = 3 - axis
    local = surface[:, :, [0, move, axis]].copy()
    local[:, :, 0] -= center[0]
    local[:, :, 1] = direction * (local[:, :, 1] - origin[move])
    if number == 3:
        valid, low, high = _limits(local.reshape(-1, 1, 3), profile)
        if (valid & (low <= 0) & (high >= 0)).any():
            centered = center.copy()
            centered[move] = origin[move]
            gap = clearance(surface.reshape(-1, 3), (axis, centered, profile[2], profile[3])).min()
            raise PlacementError(
                f"芯辊在孔中心仍与工件相交（最小节点间隙 {gap:.4f} mm）。"
                "请核对前序扩径是否完成、内孔尺寸及环件偏心。"
            )
    contact = _contact(local, profile, number == 3, name)
    position = contact + (-0.002 if number == 3 else 0.002)
    if (number != 3 and position <= 0):
        raise PlacementError(f"{name}未找到正确侧的接触位置，请核对环件方向与模具")
    if position <= 0:
        raise PlacementError(f"{name}在环件中心无安全起始间隙（{position:.4f} mm），请核对内孔与辊型")
    shift = [0., 0., 0.]
    shift[move] = float(origin[move] + direction * position - center[move])
    return shift


def _check_roll_pairs(profiles):
    # 外包圆柱分离即可排除相交；包络重叠时保守停止。
    boxes = []
    for i, (axis, center, z, radii) in enumerate(profiles):
        lower, upper = center - radii.max(), center + radii.max()
        lower[axis], upper[axis] = z[0], z[-1]
        for j, (lo, hi) in enumerate(boxes):
            if np.all(upper >= lo) and np.all(hi >= lower):
                raise PlacementError(f"{ROLL_NAMES[j]}与{ROLL_NAMES[i]}安全包络重叠，请核对辊距和前序尺寸")
        boxes.append((lower, upper))


def fit_rolls(source, dies, offset, stage, limit=None):
    points = workpiece(source) + offset
    origin = (points.min(0) + points.max(0)) / 2
    surface = _surface_faces(source, points)[:, [0, 1, 2, 2, 3, 0]].reshape(-1, 3, 3)
    profiles = [roll_profile(dies, number) for number in range(2, 6)]
    shifts, gaps = [], {}
    for number, profile in enumerate(profiles, 2):
        name = ROLL_NAMES[number - 2]
        shift = _fit_roll(surface, profile, number, origin)
        distance = max(map(abs, shift))
        if limit is not None and distance > limit:
            raise PlacementError(f"{name}需调整 {distance:.3f} mm，超过设定上限 {limit:g} mm，请核对工步尺寸和设备行程")
        profile[1][:] += shift
        shifts.append(shift)
        gaps[name] = float(clearance(points, profile).min())
        if gaps[name] < 0:
            raise PlacementError(f"工步 {stage} {name}调整后仍有干涉，节点间隙 {gaps[name]:.5f} mm")
    _check_roll_pairs(profiles)
    return shifts, gaps
