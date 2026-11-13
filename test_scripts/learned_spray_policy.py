"""Real execution adapter: NBV/mode selection stays rule based, DDPG chooses spray."""
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import DDPG, SAC, TD3
from algorithms.planning.ddpg_optimized import DemonstrationDDPG
from algorithms.planning.observations import encode_observation


class LearnedSprayPolicy:
    """Version-checked actor inference on measured state; no truth inputs."""

    def __init__(self, checkpoint, rule, config):
        path = Path(checkpoint)
        self.metadata_ = json.loads((path/'metadata.json').read_text())
        task = self._task_parameters(self.metadata_)
        if not task:
            raise ValueError('model is missing its task parameters')
        actual = (config.diameter, config.required_depth, config.required_fraction,
                  rule.pressure_, rule.standoff_)
        expected = tuple(task[k] for k in
            ('diameter', 'required_depth', 'required_fraction', 'pressure_mpa', 'standoff_m'))
        if not np.allclose(actual, expected):
            raise ValueError('Model task parameters do not match the active simulation')
        self.max_steps_ = task['max_steps']
        self.algorithm_ = self.metadata_.get('algorithm')
        if self.algorithm_:
            cls = {'ddpg': DDPG, 'ddpg_demo': DemonstrationDDPG, 'td3': TD3, 'sac': SAC}[self.algorithm_]
        else:
            cls = DDPG if self.metadata_['variant'] == 'baseline' else DemonstrationDDPG
        kwargs = {'replay_buffer_kwargs': {'demo_path': None}} if cls is DemonstrationDDPG else {}
        self.model_ = cls.load(str(path/'checkpoint'), device='cpu', **kwargs)
        self.rule_, self.config_ = rule, config
        self.standoff_, self.pressure_ = rule.standoff_, rule.pressure_
        self.steps_ = 0

    @staticmethod
    def _task_parameters(metadata):
        """模型训练所用任务的参数；task_name 优先于 metadata 里复制的一份。

        2026-11-10 之前的 phase7_train_large.py 把大任务的参数写进了所有模型
        的 metadata（不看 --task-name），所以宽/细射流模型的 task_parameters
        不可信。有 task_name 时以任务 yaml 为准，避免误判不匹配。
        """
        name = metadata.get('task_name')
        if name:
            import yaml
            from pathlib import Path as _Path
            candidates = [_Path(__file__).resolve().parents[1]/f'src/hydromining_robot/config/phase7_{name}_task.yaml',
                          _Path(f'src/hydromining_robot/config/phase7_{name}_task.yaml')]
            for candidate in candidates:
                if candidate.exists():
                    return yaml.safe_load(candidate.read_text())
        return metadata.get('task_parameters')

    def reset_episode(self):
        self.steps_ = 0
        self.rule_.reset_episode()

    def decide(self, state, assessment, change, surface, frame, view_poses, visibility, region_mask):
        action = self.rule_.decide(state, assessment, change, surface, frame, view_poses, visibility, region_mask)
        if action['type'] != 'spray':
            return action
        obs = encode_observation(state, change, assessment, surface.centers_,
                                 self.config_.required_depth,
                                 confidence_k=self.config_.confidence_k,
                                 steps=self.steps_, max_steps=self.max_steps_,
                                 diameter=self.config_.diameter,
                                 pressure=self.pressure_, standoff=self.standoff_)
        # 训练时降采样过观测（--obs-grid<25）的模型，推理前必须做同一降维。
        grid = self.metadata_.get('obs_grid', 25) or 25
        if grid < 25:
            from experiments.common.env_wrappers import downsample_observation
            obs = downsample_observation(obs, grid)
        residual = bool(self.metadata_.get('residual'))
        base_uv = np.asarray(action['uv'], float)
        base_duration = float(action['duration'])
        if residual:
            # 残差模型的观测多 3 维：当前规则动作的归一化特征。
            half = self.config_.diameter/2
            obs = np.concatenate([obs, np.array(
                [base_uv[0]/half, base_uv[1]/half, (base_duration-5.)/3.], dtype=np.float32)])
        if obs.shape != self.model_.observation_space.shape:
            raise ValueError('Model observation schema mismatch')
        vector, _ = self.model_.predict(obs, deterministic=True)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError('Invalid learned action')
        self.steps_ += 1
        name = self.algorithm_ or 'DDPG ' + self.metadata_['variant']
        if residual:
            # 残差语义与训练/评估包装一致：物理量限幅后叠加到规则动作上。
            duv = float(self.metadata_.get('duv_limit', .05))
            dduration = float(self.metadata_.get('dduration_limit', 2.))
            uv = base_uv + np.clip(vector[:2], -1, 1)*duv
            radius = np.linalg.norm(uv)
            half = self.config_.diameter/2
            if radius > half:
                uv *= half/radius
            duration = float(np.clip(base_duration + np.clip(vector[2], -1, 1)*dduration, 2., 8.))
            action.update(uv=uv, duration=duration, rationale=(
                f'{name} 残差：规则 {np.round(base_uv, 3).tolist()} {base_duration:.1f}s '
                f'+ Δ{np.round(uv-base_uv, 3).tolist()} {duration-base_duration:+.1f}s '
                f'→ {np.round(uv, 3).tolist()} {duration:.1f}s'))
            return action
        uv = np.clip(vector[:2], -1, 1)*(self.config_.diameter/2)
        radius = np.linalg.norm(uv)
        if radius > self.config_.diameter/2:
            uv *= (self.config_.diameter/2)/radius
        duration = float(5+3*np.clip(vector[2],-1,1))
        action.update(uv=uv,duration=duration,rationale=f'{name}: target {uv.tolist()}, {duration:.2f}s')
        return action
