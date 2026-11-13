"""Actual Gazebo GUI camera service and rendered screenshot evidence (gz-gui8)."""
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from algorithms.perception.kinematics import look_at


def _mine_model(name, pose, xml):
    """把一段 SDF 模型文本解析为 Element，供世界拼装。"""
    model = ET.fromstring(xml)
    model.set('name', name)
    pose_el = model.find('pose')
    if pose_el is None:
        pose_el = ET.SubElement(model, 'pose')
    values = list(pose) + ([0, 0, 0] if len(pose) == 3 else [])
    pose_el.text = ' '.join(map(str, values))
    return model


def _box(name, pose, size, mat):
    """视觉用长方体道具（无碰撞，不进物理）。"""
    return _mine_model(name, pose, (
        '<model><static>true</static><link name="link">'
        '<visual name="v"><geometry><box>'
        f'<size>{size[0]} {size[1]} {size[2]}</size></box></geometry>'
        f'{mat}</visual></link></model>'))


def _cyl(name, pose, radius, length, mat, axis='z'):
    """视觉用圆柱道具；axis 决定躺放方向（x/y）。"""
    rot = {'z': '0 0 0', 'x': '0 1.5708 0', 'y': '1.5708 0 0'}[axis]
    return _mine_model(name, pose, (
        '<model><static>true</static><link name="link">'
        '<visual name="v"><geometry><cylinder>'
        f'<radius>{radius}</radius><length>{length}</length></cylinder></geometry>'
        f'{mat}</visual></link></model>'))


# 常用材质
_MAT_ROCK = ('<material><ambient>0.10 0.095 0.09 1</ambient>'
             '<diffuse>0.19 0.18 0.17 1</diffuse>'
             '<specular>0.03 0.03 0.03 1</specular></material>')
_MAT_COAL = ('<material><ambient>0.035 0.03 0.028 1</ambient>'
             '<diffuse>0.07 0.062 0.055 1</diffuse>'
             '<specular>0.05 0.05 0.05 1</specular></material>')
_MAT_STEEL = ('<material><ambient>0.13 0.11 0.08 1</ambient>'
              '<diffuse>0.24 0.20 0.13 1</diffuse>'
              '<specular>0.30 0.26 0.18 1</specular></material>')
_MAT_DARK = ('<material><ambient>0.07 0.065 0.06 1</ambient>'
             '<diffuse>0.12 0.11 0.10 1</diffuse></material>')
_MAT_WATER = ('<material><ambient>0.03 0.07 0.10 1</ambient>'
              '<diffuse>0.06 0.14 0.20 1</diffuse>'
              '<specular>0.5 0.5 0.5 1</specular></material>')
_MAT_YELLOW = ('<material><ambient>0.30 0.24 0.05 1</ambient>'
               '<diffuse>0.55 0.44 0.08 1</diffuse></material>')
_MAT_GREEN = ('<material><ambient>0.06 0.12 0.07 1</ambient>'
              '<diffuse>0.10 0.20 0.12 1</diffuse></material>')
_MAT_NET = ('<material><ambient>0.25 0.22 0.10 0.4</ambient>'
            '<diffuse>0.45 0.40 0.18 0.4</diffuse></material>')


def _hydraulic_support(name, x, y, z_base, height, width=0.62):
    """一架液压支架：底座 + 双立柱 + 顶梁 + 护帮板（视觉体）。"""
    parts = []
    parts.append(_box(f'{name}_base', (x, y, z_base + 0.06), (0.9, width, 0.12), _MAT_STEEL))
    leg_h = height - 0.30
    for tag, dy in (('l', -width/2 + 0.10), ('r', width/2 - 0.10)):
        parts.append(_cyl(f'{name}_leg_{tag}', (x + 0.10, y + dy, z_base + 0.12 + leg_h/2),
                          0.055, leg_h, _MAT_STEEL))
    parts.append(_box(f'{name}_canopy', (x + 0.02, y, z_base + height - 0.10),
                      (1.05, width, 0.10), _MAT_STEEL))
    parts.append(_box(f'{name}_cbar', (x + 0.45, y, z_base + height - 0.32),
                      (0.28, width, 0.34), _MAT_STEEL))
    return parts


def _apply_mine_scene(world):
    """把测试台改为长壁工作面 cutaway（对照用户提供的三张布置图）。

    布局（世界坐标；煤壁前面板在 x≈1.5，z 0..3，倾角同配置 -1.92 rad）：
    - 机器人所在工作面底板（z=0，x<1.5）；
    - 煤壁悬空：下方为运输顺槽（下巷，底板 z=-1.0，x 1.5..3.5），
      巷内下排液压支架托住煤壁底缘，含水池/煤仓/变电所/躲避硐/下位机；
    - 煤壁上方沿倾向延续顶板岩层 + 上巷（回风巷）一排液压支架；
    - 采区边界煤柱（x=3.5 端墙）+ 两道风门；开切眼在 y=+2 侧，挂柔性防护网；
    - 风筒、管缆、照明灯、粉尘。
    全部道具为纯视觉体（无碰撞），不改物理与 URDF；机械臂保持可动。
    """
    scene = world.find('./world/scene')
    if scene is not None:
        scene.find('ambient').text = '.05 .047 .043 1'
        scene.find('background').text = '.015 .015 .02 1'
        scene.find('shadows').text = 'true'
    for light in world.findall('./world/light'):
        name = light.get('name')
        if name == 'sun':
            light.find('diffuse').text = '.22 .20 .17 1'
            light.find('specular').text = '.04 .035 .03 1'
            light.find('direction').text = '-0.25 0.3 -1'
            light.find('pose').text = '0 0 6 0 0 0'
        elif name == 'side_light':
            light.find('pose').text = '-1.2 0.8 2.2 0 0 0'
            light.find('diffuse').text = '.40 .33 .24 1'
            light.find('specular').text = '.06 .05 .035 1'
            light.find('attenuation/range').text = '9'
    world_el = world.find('./world')

    # ---- 灯光（巷道暖光）----
    headlamp = ET.fromstring(
        '<light name="headlamp" type="point">'
        '<pose>0.15 0 1.35 0 0 0</pose>'
        '<diffuse>1.0 0.9 0.72 1</diffuse>'
        '<specular>0.18 0.14 0.09 1</specular>'
        '<attenuation><range>7</range><linear>0.10</linear>'
        '<constant>0.4</constant><quadratic>0.02</quadratic></attenuation>'
        '</light>')
    world_el.append(headlamp)
    for i, lx in enumerate((1.9, 2.6, 3.2)):
        world_el.append(ET.fromstring(
            f'<light name="gate_light_{i}" type="point">'
            f'<pose>{lx} 0 -0.15 0 0 0</pose>'
            '<diffuse>0.85 0.75 0.55 1</diffuse>'
            '<specular>0.1 0.08 0.05 1</specular>'
            '<attenuation><range>4.5</range><linear>0.3</linear>'
            '<constant>0.3</constant><quadratic>0.05</quadratic></attenuation>'
            '</light>'))

    # ---- 原地平面的视觉改为"工作面底板 + 下巷"（碰撞平面保留，仅机器人脚下）----
    ground = None
    for model in world.findall('./world/model'):
        if model.get('name') == 'ground':
            ground = model
    if ground is not None:
        visual = ground.find('link/visual')
        if visual is not None:
            ground.find('link').remove(visual)   # 隐藏整片浅灰地平面
    floor_mat = ('<material><ambient>0.075 0.068 0.06 1</ambient>'
                 '<diffuse>0.13 0.115 0.10 1</diffuse>'
                 '<specular>0.02 0.02 0.02 1</specular></material>')
    # 工作面底板（机器人脚下，z≈0）
    world_el.append(_box('workfloor', (-1.3, 0, -0.05), (5.6, 9.0, 0.1), floor_mat))
    # 下巷底板（z=-1.0）
    world_el.append(_box('gatefloor', (2.45, 0, -1.05), (2.1, 9.0, 0.1), floor_mat))
    # 下巷端部挡砟墙（x 1.42 处从 -1.0 到 0 的立面，露出悬空煤壁底缘）
    world_el.append(_box('gate_upslope', (1.48, 0, -0.52), (0.16, 9.0, 1.0), _MAT_ROCK))

    # ---- 采区边界煤柱与巷帮（围岩）----
    world_el.append(_box('rib_far', (3.75, 0, 1.2), (0.5, 9.0, 4.6), _MAT_ROCK))
    world_el.append(_box('rib_left', (2.5, 2.25, 1.2), (3.0, 0.5, 4.6), _MAT_ROCK))
    world_el.append(_box('rib_right', (2.5, -2.25, 1.2), (3.0, 0.5, 4.6), _MAT_ROCK))
    # 顶板（水平大顶板，压住上巷之上）
    world_el.append(_box('roof_slab', (0.8, 0, 5.6), (9.0, 9.0, 0.5), _MAT_ROCK))

    # ---- 倾斜煤层延续：顶板岩层 + 沿倾向的煤层条带（视觉加高煤壁）----
    coal_rot = world.find('./world/include/pose').text.split()[3:]
    coal_pose = [float(v) for v in world.find('./world/include/pose').text.split()]
    # 顶板岩层：与煤层同倾角，贴在煤壁顶部之上（沿倾向上移）
    from scipy.spatial.transform import Rotation as _Rot
    rot = _Rot.from_euler('xyz', coal_pose[3:])
    dip = rot.apply([1.0, 0., 0.])            # 倾向单位向量
    top_base = np.array(coal_pose[:3]) + dip * 1.45   # 煤壁顶缘外侧
    slab = _box('seam_roof_band', (top_base[0], top_base[1], top_base[2]),
                (2.6, 3.9, 0.9), _MAT_ROCK)
    slab.find('pose').text = ' '.join(map(str, [*top_base, *coal_rot]))
    world_el.append(slab)
    # 煤层条带（顶板之下、煤壁之上的未采煤，视觉上加高煤壁）
    coal_base = np.array(coal_pose[:3]) + dip * 1.15
    band = _box('seam_coal_band', (coal_base[0], coal_base[1], coal_base[2]),
                (2.6, 3.2, 0.75), _MAT_COAL)
    band.find('pose').text = ' '.join(map(str, [*coal_base, *coal_rot]))
    world_el.append(band)
    # 底板岩层（下巷之下，沿倾向下延）
    floor_base = np.array(coal_pose[:3]) + dip * (-1.9) + np.array([0.15, 0., -0.55])
    under = _box('seam_floor_band', (floor_base[0], floor_base[1], floor_base[2]),
                 (2.8, 3.9, 1.3), _MAT_ROCK)
    under.find('pose').text = ' '.join(map(str, [*floor_base, *coal_rot]))
    world_el.append(under)

    # ---- 上巷液压支架排（8 架，托住顶板岩层）----
    for i, y in enumerate(np.linspace(-1.68, 1.68, 8)):
        base = np.array(coal_pose[:3]) + dip * 2.15
        for part in _hydraulic_support(f'sup_top_{i}', base[0] + 0.10, y,
                                       base[2] - 0.55, 1.15):
            world_el.append(part)
    # ---- 下巷液压支架排（8 架，托住悬空煤壁底缘）----
    for i, y in enumerate(np.linspace(-1.68, 1.68, 8)):
        for part in _hydraulic_support(f'sup_bot_{i}', 2.12, y, -1.0, 1.15):
            world_el.append(part)

    # ---- 开切眼（y=+2 侧豁口）+ 柔性防护网 ----
    world_el.append(_box('cutaway_floor', (2.45, 2.6, -1.05), (2.1, 2.2, 0.1), floor_mat))
    world_el.append(_box('protect_net', (2.42, 2.05, -0.45), (2.0, 0.06, 1.1), _MAT_NET))
    world_el.append(_box('net_post_l', (1.5, 2.05, -0.5), (0.08, 0.08, 1.2), _MAT_STEEL))
    world_el.append(_box('net_post_r', (3.4, 2.05, -0.5), (0.08, 0.08, 1.2), _MAT_STEEL))

    # ---- 风门两道（采区边界煤柱上，1670 回风门 / 1610 进风门）----
    for i, (dy, tag) in enumerate(((0.95, 'return_1670'), (-0.95, 'intake_1610'))):
        world_el.append(_box(f'door_{tag}_frame', (3.62, dy, -0.45), (0.18, 1.0, 1.3), _MAT_YELLOW))
        world_el.append(_box(f'door_{tag}_leaf', (3.56, dy, -0.48), (0.06, 0.8, 1.15), _MAT_DARK))

    # ---- 下巷设备：水池 / 煤仓口 / 变电所 / 躲避硐 / 下位机 ----
    world_el.append(_box('water_tank', (3.15, -1.75, -0.82), (0.7, 0.7, 0.36), _MAT_WATER))
    world_el.append(_box('tank_rim', (3.15, -1.75, -0.62), (0.76, 0.76, 0.05), _MAT_STEEL))
    bunker = _cyl('coal_bunker', (3.15, 1.75, -0.55), 0.45, 0.9, _MAT_DARK)
    world_el.append(bunker)
    world_el.append(_box('substation', (3.3, -1.0, -0.62), (0.55, 0.9, 0.78), _MAT_GREEN))
    world_el.append(_box('substation_legs', (3.3, -1.0, -0.95), (0.5, 0.85, 0.1), _MAT_STEEL))
    world_el.append(_box('refuge_room', (3.05, 1.05, -0.55), (0.9, 0.8, 0.9), _MAT_ROCK))
    world_el.append(_box('remote_unit', (2.0, -1.9, -0.78), (0.4, 0.3, 0.45), _MAT_DARK))

    # ---- 风筒（黄色，沿下巷顶敷设）+ 管缆（两根细管）----
    world_el.append(_cyl('vent_duct', (2.45, -2.05, -0.15), 0.16, 2.0, _MAT_YELLOW, axis='x'))
    world_el.append(_cyl('pipe_water', (2.45, 2.02, -0.85), 0.045, 2.0, _MAT_STEEL, axis='x'))
    world_el.append(_cyl('pipe_cable', (2.45, 1.94, -0.78), 0.03, 2.0, _MAT_DARK, axis='x'))

    # ---- 照明灯串（下巷顶 + 工作面顶）----
    for i, lx in enumerate((1.9, 2.6, 3.2)):
        world_el.append(_box(f'lamp_{i}', (lx, 0, -0.05), (0.3, 0.12, 0.06), _MAT_YELLOW))
    # ---- 机器人履带底盘 + 护罩（视觉体，机械臂不动它，可正常运动）----
    world_el.append(_box('chassis_deck', (0.0, 0, 0.33), (0.92, 0.62, 0.10), _MAT_STEEL))
    world_el.append(_box('chassis_body', (-0.08, 0, 0.20), (0.72, 0.5, 0.18), _MAT_DARK))
    for tag, dy in (('l', 0.30), ('r', -0.30)):
        world_el.append(_cyl(f'track_{tag}', (0.02, dy, 0.12), 0.115, 1.0, _MAT_DARK, axis='x'))
        for wx in (-0.32, 0.02, 0.36):
            world_el.append(_cyl(f'roller_{tag}_{wx}', (wx, dy, 0.12), 0.05, 0.12,
                                 _MAT_STEEL, axis='y'))
    for tag, dy in (('l', 0.34), ('r', -0.34)):
        world_el.append(_box(f'canopy_post_{tag}', (-0.38, dy, 1.05), (0.09, 0.09, 1.4), _MAT_STEEL))
    world_el.append(_box('canopy_top', (-0.10, 0, 1.80), (0.95, 0.95, 0.07), _MAT_YELLOW))

    # ---- 粉尘（工作面 + 下巷各一处）----
    world_el.append(_mine_model('dust_face', (0.9, 0, 2.3), (
        '<model><static>true</static><link name="dust_link">'
        '<particle_emitter name="e" type="point">'
        '<emitting>true</emitting><size>1.0 3.0 1.0</size>'
        '<particle_size>0.028 0.028 0.028</particle_size><lifetime>9</lifetime>'
        '<rate>22</rate>'
        '<color_start>0.50 0.46 0.40 0.22</color_start>'
        '<color_end>0.32 0.30 0.27 0.0</color_end>'
        '<min_velocity>0.01</min_velocity><max_velocity>0.05</max_velocity>'
        '</particle_emitter></link></model>')))
    world_el.append(_mine_model('dust_gate', (2.5, 0, -0.3), (
        '<model><static>true</static><link name="dust_link">'
        '<particle_emitter name="e" type="point">'
        '<emitting>true</emitting><size>1.6 3.6 0.6</size>'
        '<particle_size>0.03 0.03 0.03</particle_size><lifetime>10</lifetime>'
        '<rate>14</rate>'
        '<color_start>0.45 0.42 0.38 0.16</color_start>'
        '<color_end>0.30 0.28 0.26 0.0</color_end>'
        '<min_velocity>0.01</min_velocity><max_velocity>0.04</max_velocity>'
        '</particle_emitter></link></model>')))


def write_scene_world(source, output, coal_pose=None, low_light=False,
                      status_panel=False, mine=False):
    """Create the requested world from the existing Harmonic scene."""
    world = ET.parse(source)
    if mine:
        _apply_mine_scene(world)
    if coal_pose is not None:
        world.find('./world/include/pose').text = ' '.join(map(str, coal_pose))
    if low_light:
        world.find('./world/scene/ambient').text = '.04 .04 .04 1'
        world.find('./world/scene/background').text = '.03 .03 .03 1'
        for light in world.findall('./world/light'):
            light.find('diffuse').text = '.08 .08 .08 1'
            light.find('specular').text = '.02 .02 .02 1'
    if status_panel:
        config = (Path.home()/'.gz/sim/8/gui.config').read_text()
        defaults = ET.fromstring('<root>'+config.split('?>', 1)[-1]+'</root>')
        gui = ET.SubElement(world.find('./world'), 'gui', {'fullscreen': '0'})
        for plugin in defaults.findall('plugin'):
            gui.append(plugin)
        plugin = ET.SubElement(gui, 'plugin', {'filename': 'HydrominingStatus', 'name': 'Hydromining status'})
        settings = ET.SubElement(plugin, 'gz-gui')
        ET.SubElement(settings, 'property', {'key': 'state', 'type': 'string'}).text = 'floating'
        ET.SubElement(settings, 'property', {'key': 'width', 'type': 'double'}).text = '340'
        ET.SubElement(settings, 'property', {'key': 'height', 'type': 'double'}).text = '220'
        ET.SubElement(settings, 'property', {'key': 'y', 'type': 'double'}).text = '90'
    world.write(output, encoding='utf-8', xml_declaration=True)


def request(service, kind, message):
    result = subprocess.run(['gz','service','-s',service,'--reqtype',kind,'--reptype',
                             'gz.msgs.Boolean','--timeout','5000','--req',message],
                            capture_output=True,text=True,timeout=8)
    if result.returncode or 'data: true' not in result.stdout:
        raise RuntimeError(f'GUI service {service}: {result.stdout} {result.stderr}')


def capture_gui(output, center, label='final', move=True):
    """Move camera close to the task region and require a real PNG to appear."""
    output=Path(output)/'gui'/label;output.mkdir(parents=True,exist_ok=True)
    if move:
        center=np.asarray(center,float)
        offsets = {'before': [-1.35, -.85, .55], 'spraying': [-1., -.65, .4],
                   'final': [-.55, -.3, .22], 'overview': [-2.4, -2.2, 0.2]}
        offset = offsets.get(label, [-.55, -.3, .22])
        pose=look_at(center+np.array(offset),center)
        q=Rotation.from_matrix(pose[:3,:3]).as_quat();p=pose[:3,3]
        message='pose {position {x:%g y:%g z:%g} orientation {x:%g y:%g z:%g w:%g}}'%(*p,*q)
        request('/gui/move_to/pose','gz.msgs.GUICamera',message)
        # CameraTracking animates the view over roughly one second.
        time.sleep(1.5)
    before=set(output.glob('*.png'))
    request('/gui/screenshot','gz.msgs.StringMsg','data: '+__import__('json').dumps(str(output.resolve())))
    deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        files=set(output.glob('*.png'))-before
        if files:
            return {'screenshot':str(max(files,key=lambda p:p.stat().st_mtime)), 'actual_gui_render':True}
        time.sleep(.1)
    raise TimeoutError('GUI accepted screenshot request but no PNG was rendered')
