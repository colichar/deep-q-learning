from dataclasses import asdict, dataclass, fields
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 0.00025
    memory_size: int = 1_000_000
    memory_warmup: int = 50_000
    batch_size: int = 32
    max_train_transitions: int = 60_000
    update_main_freq: int = 4
    update_target_freq: int = 10_000
    log_freq: int = 10_000
    average_loss_freq: int = 400
    discount: float = 0.99
    checkpoint_freq: int = 25_000
    replay_checkpoint_freq: int | None = None
    optimizer: str = 'rmsprop'
    num_envs: int = 1
    double_dqn: bool = False
    run_name: str | None = None
    seed: int | None = None
    deterministic: bool = False
    periodic_weights_freq: int | None = None

    def __post_init__(self):
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**32):
            raise ValueError('seed must be an integer between 0 and 2**32 - 1')
        if type(self.deterministic) is not bool or (self.deterministic and self.seed is None):
            raise ValueError('deterministic must be a boolean; deterministic training requires a seed')
        if self.replay_checkpoint_freq is None:
            object.__setattr__(self, 'replay_checkpoint_freq', self.checkpoint_freq)
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == 'periodic_weights_freq' and value is None:
                continue
            if field.type is int or field.name in ('replay_checkpoint_freq', 'periodic_weights_freq'):
                minimum = 0 if field.name in ('memory_warmup', 'max_train_transitions') else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f'{field.name} must be an integer >= {minimum}')
            elif field.type is float and (type(value) not in (int, float) or not isfinite(value)):
                raise ValueError(f'{field.name} must be a finite number')
        if self.learning_rate <= 0 or not 0 <= self.discount <= 1:
            raise ValueError('learning_rate must be positive and discount must be between 0 and 1')
        if self.optimizer not in ('adam', 'rmsprop') or type(self.double_dqn) is not bool:
            raise ValueError('optimizer must be adam or rmsprop and double_dqn must be a boolean')
        if self.run_name is not None and (not isinstance(self.run_name, str) or not self.run_name.strip()
                                          or self.run_name in ('.', '..') or Path(self.run_name).name != self.run_name):
            raise ValueError('run_name must be a single directory name')
        if self.replay_checkpoint_freq % self.checkpoint_freq:
            raise ValueError('replay_checkpoint_freq must be a multiple of checkpoint_freq')
        if self.memory_size // self.num_envs < 5:
            raise ValueError('memory_size must allow a four-frame state and a next frame per environment')

    def check_resume(self, saved):
        operational = {'max_train_transitions', 'log_freq', 'average_loss_freq', 'checkpoint_freq',
                       'replay_checkpoint_freq', 'periodic_weights_freq', 'run_name'}
        for name, value in asdict(self).items():
            if name not in operational and saved[name] != value:
                raise ValueError(f'Cannot resume with {name}={value!r}; checkpoint uses {saved[name]!r}')
