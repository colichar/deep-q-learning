from src.utils.preprocessor import Preprocessor
from src.utils.replay_memory import VectorizedReplayMemory
from src.utils.checkpoint_store import CheckpointStore
from src.utils.weights_store import DEFAULT_METRIC, WeightsStore, validate_evaluation
from src.utils.training_config import TrainingConfig
from src.utils.training_rng import configure_training_rng, restore_training_rng, training_rng_state
from src.utils.metrics_history import METRICS_HEADERS, reconcile_metrics
from src.models.cnn import CNNModelPY
from src.utils.space_invaders import make_space_invaders_training_env

from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from torch import where, no_grad, tensor, stack, save, load, device as torch_device
from torch.cuda import is_available
import numpy as np
from numpy import mean, random, array, zeros as np_zeros, sign
import matplotlib.pyplot as plt
import csv
from dataclasses import asdict
import glob
import os
import pickle
import time
from pathlib import Path

class ExplorationVsExploitation:
    """
    This class handles the epsilon-greedy strategy which will be used to determine whether
    we will choose an action to explore new possibilites or exploit the accumulated experience.
    """

    def __init__(self,
                 dqn_model: CNNModelPY,
                 n_actions: int,
                 eps_initial: float = 1.0,
                 eps_final: float = 0.1,
                 start_transition: int = 0,
                 end_transition: int = 1000000):
        """
        Initiates an ExplorationVsExploitation object with a CNNModel object and hyperparameters.
        """
        self.eps_initial = eps_initial
        self.eps_final = eps_final
        self.start_transition = start_transition
        self.end_transition = end_transition
        self.slope = (self.eps_initial - self.eps_final) / (self.start_transition - self.end_transition)
        self.intercept = eps_initial - self.slope * self.start_transition

        self.n_actions = n_actions

        self.dqn_model = dqn_model

    def get_epsilon(self, transition_num: int = 0) -> float:
        """Returns epsilon at the given collected-transition count."""
        if transition_num <= self.start_transition:
            return self.eps_initial
        elif self.start_transition < transition_num < self.end_transition:
            return self.slope * transition_num + self.intercept
        else:
            return self.eps_final

    def __call__(self, curr_states, transition_num: int = 0):
        """
        When the object is called, it will return an action to be performed by the agent.
        Accepts either a single state (C, H, W) or a batch of N states (N, C, H, W); each
        state independently explores or exploits per the epsilon-greedy schedule, with the
        exploiting states sharing a single forward pass through the main network. Returns a
        single int for a single state, or an array of N ints for a batch.
        """
        single_state = curr_states.dim() == 3
        if single_state:
            curr_states = curr_states.unsqueeze(0)

        n = curr_states.shape[0]
        eps = self.get_epsilon(transition_num)

        actions = random.randint(self.n_actions, size=n)
        exploit_idx = np.where(random.random(n) >= eps)[0]

        if len(exploit_idx) > 0:
            # we choose the action yielding the highest reward according to our main model
            model_prediction = self.dqn_model.best_action(
                curr_states[exploit_idx].to(self.dqn_model.device).float().div(255.0)
            )
            actions[exploit_idx] = model_prediction.cpu().numpy()

        return int(actions[0]) if single_state else actions


class SpaceInvaderAgent:
    best_eval_score: float | None = None
    best_eval_transitions: int | None = None
    periodic_weights_freq: int | None = None

    def __init__(
            self,
            learning_rate=0.00025,
            memory_size=10 ** 6,
            memory_warmup=50_000,
            batch_size=32,
            max_train_transitions=60_000,  # > memory_warmup so a default run actually logs something
            update_main_freq=4,
            update_target_freq=10_000,
            log_freq=10_000,
            average_loss_freq=400,  # 20
            discount=0.99,
            checkpoint_freq=25_000,
            checkpoint_path=None,
            replay_checkpoint_freq=None,
            optimizer="adam",
            num_envs=1,
            double_dqn=False,
            run_name=None,
            seed=None,
            deterministic=False,
            periodic_weights_freq=None,
    ):
        self.config = TrainingConfig(
            learning_rate=learning_rate,
            memory_size=memory_size,
            memory_warmup=memory_warmup,
            batch_size=batch_size,
            max_train_transitions=max_train_transitions,
            update_main_freq=update_main_freq,
            update_target_freq=update_target_freq,
            log_freq=log_freq,
            average_loss_freq=average_loss_freq,
            discount=discount,
            checkpoint_freq=checkpoint_freq,
            replay_checkpoint_freq=replay_checkpoint_freq,
            periodic_weights_freq=periodic_weights_freq,
            optimizer=optimizer,
            num_envs=num_envs,
            double_dqn=double_dqn,
            run_name=run_name,
            seed=seed,
            deterministic=deterministic,
        )
        configure_training_rng(seed, deterministic)
        self.num_envs = num_envs
        self.vec_env = self._make_vec_env(num_envs)
        n_actions = self.vec_env.single_action_space.n

        self.completed_transitions = 0

        self.batch_size = batch_size
        self.max_train_transitions = max_train_transitions
        self.memory_warmup = memory_warmup
        self.memory_size = memory_size
        self.update_main_freq = update_main_freq
        self.update_target_freq = update_target_freq
        self.average_loss_freq = average_loss_freq
        self.log_freq = log_freq
        self.discount = discount
        self.double_dqn = double_dqn
        self._metrics_rows = {name: 0 for name in METRICS_HEADERS}
        self.checkpoint_freq = checkpoint_freq
        self.replay_checkpoint_freq = self.config.replay_checkpoint_freq
        self.checkpoint_path = checkpoint_path
        self.periodic_weights_freq = periodic_weights_freq

        self.device = torch_device("cuda" if is_available() else "cpu")

        self.MainModel = CNNModelPY(n_actions, learning_rate, device=self.device, optimizer=optimizer)
        self.TargetModel = CNNModelPY(n_actions, device=self.device)
        self.TargetModel.set_weights(self.MainModel.get_weights())

        self._initial_env_seed = seed
        self.Preprocessor = Preprocessor()
        self.ReplayMemory = VectorizedReplayMemory(self.num_envs, self.memory_size, self.batch_size)
        self.ExploreVsExploit = ExplorationVsExploitation(self.MainModel, n_actions)

        # Used to set the restart boundary between loaded replay and fresh new games
        self._replay_restored_unmarked = False

        self.losses = []

        self.transition_nums = []
        self.averaged_losses = []
        self.rewards = []
        self._logged_reward_idx = 0  # index into self.rewards not yet folded into a log print
        self._logged_loss_idx = 0
        self.cumulative_wall_clock_seconds = 0.0

    @staticmethod
    def _make_vec_env(num_envs):
        """SyncVectorEnv at num_envs == 1 keeps single-env training behaviorally identical
        (no subprocess indirection); AsyncVectorEnv (subprocess-based) is used for N > 1
        so N sub-envs actually step in parallel."""
        env_fns = [make_space_invaders_training_env for _ in range(num_envs)]
        return SyncVectorEnv(env_fns) if num_envs == 1 else AsyncVectorEnv(env_fns)

    @staticmethod
    def _freq_due(transition_num, num_envs, freq):
        """
        Whether a vector tick collecting transitions from `transition_num` through
        `transition_num + num_envs - 1` crosses a scheduling threshold.
        """
        return (transition_num - 1) // freq != (transition_num + num_envs - 1) // freq

    @staticmethod
    def _thresholds_crossed(before, after, freq):
        """Count frequency thresholds in (before, after]."""
        return after // freq - before // freq

    def update_step(self):
        minibatch = self.ReplayMemory.get_batch()

        # Extract individual components from minibatch
        curr_states, new_states, curr_actions, rewards, terminal_mask = minibatch

        # Replay memory lives on host RAM regardless of device stored as uint8 (0-255)
        # Transfer as uint8 and cast/scale to [0, 1] on-device, rather than normalizing on CPU
        # saves host-side work and PCIe bandwidth (issue #23).
        curr_states = curr_states.to(self.device).float().div(255.0)
        new_states = new_states.to(self.device).float().div(255.0)
        curr_actions = curr_actions.to(self.device)
        rewards = rewards.to(self.device)
        terminal_mask = terminal_mask.to(self.device)

        # Calculate Q values for non-terminal transitions
        with no_grad():
            if self.double_dqn:
                next_actions = self.MainModel.best_action(new_states)
                target_pred = self.TargetModel(new_states).gather(
                    1, next_actions.unsqueeze(1)
                ).squeeze(1)
            else:
                target_pred = self.TargetModel.best_reward(new_states)

        target_q = rewards + self.discount * target_pred

        # For terminal transitions, use rewards directly
        target_q = where(terminal_mask, rewards, target_q)

        predictions = self.MainModel(curr_states)
        selected_q_values = predictions.gather(1, curr_actions.long().unsqueeze(1)).squeeze(1)

        loss = self.MainModel.custom_huber_loss(target_q, selected_q_values)

        self.MainModel.optimizer.zero_grad()
        loss.backward()
        self.MainModel.optimizer.step()

        return loss

    def train(self):
        episode_csv_path = None
        loss_csv_path = None
        if self.checkpoint_path:
            metrics_dir = Path(self.checkpoint_path) / "metrics"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            episode_csv_path = metrics_dir / "episodes.csv"
            loss_csv_path = metrics_dir / "losses.csv"
            if self.completed_transitions == 0:
                self._guard_against_unrelated_run(episode_csv_path)
                self._guard_against_unrelated_run(loss_csv_path)
            self._init_metrics_csv(episode_csv_path, METRICS_HEADERS["episodes.csv"])
            self._init_metrics_csv(loss_csv_path, METRICS_HEADERS["losses.csv"])

        session_start = time.time()
        episode_num = len(self.rewards)

        transition_num = self.completed_transitions + 1
        budget_end = self.max_train_transitions + self.completed_transitions

        if transition_num <= budget_end:
            # Mark restart boundary of loaded memories
            if self._replay_restored_unmarked:
                self.ReplayMemory.mark_restart_boundaries()
                self._replay_restored_unmarked = False
            # Gymnasium gives worker i the initial seed + i; later resets continue its RNG.
            observations, info = self.vec_env.reset(seed=self._initial_env_seed)
            self._initial_env_seed = None
            curr_states = self.Preprocessor.initialize_state_vec(observations)
            prev_lives = array(info["lives"])
            episode_rewards = np_zeros(self.num_envs)
            reset_pending = np.zeros(self.num_envs, dtype=bool)

            while transition_num <= budget_end:
                if reset_pending.any():
                    reset_obs, reset_info = self.vec_env.reset(options={"reset_mask": reset_pending.copy()})
                    reset_frames = [self.Preprocessor.preprocess_frame(reset_obs[i]) for i in np.flatnonzero(reset_pending)]
                    curr_states[reset_pending] = stack(reset_frames).repeat(1, 4, 1, 1)
                    prev_lives[reset_pending] = reset_info["lives"][reset_pending]

                # take actions, one per sub-env
                curr_actions = self.ExploreVsExploit(curr_states, transition_num)

                new_raw_obs, rewards, terminated, truncated, info = self.Preprocessor.step_with_skip_vec(
                    self.vec_env, curr_actions
                )

                lives = array(info["lives"])
                done = terminated | truncated
                life_lost = lives < prev_lives
                prev_lives = lives

                episode_rewards += rewards

                clipped_rewards = sign(rewards)

                # create new sequences with the new frames
                new_states, new_frames = self.Preprocessor.new_state_vec(new_raw_obs, curr_states)

                # store new frames, one per sub-env
                replay_count_before = self.ReplayMemory.count
                self.ReplayMemory.add_frames(
                    new_frames.numpy(), curr_actions, clipped_rewards,
                    life_lost | terminated, boundaries=life_lost | done,
                )
                completed_before = self.completed_transitions
                self.completed_transitions += self.num_envs

                # Resuming without replay starts a new warmup regardless of progress.
                warmed_up = self.ReplayMemory.count > self.memory_warmup

                # Replay may be empty after resume; only thresholds reached with enough
                # newly collected experience are eligible, not missed earlier thresholds.
                last_ineligible_transition = completed_before + max(0, self.memory_warmup - replay_count_before)
                update_count = self._thresholds_crossed(
                    last_ineligible_transition, self.completed_transitions, self.update_main_freq
                ) if warmed_up else 0
                for _ in range(update_count):
                    loss = self.update_step()
                    self.losses.append(loss.item())

                # perform weights update for target model
                if self._freq_due(transition_num, self.num_envs, self.update_target_freq) and warmed_up:
                    self.TargetModel.set_weights(self.MainModel.get_weights())
                    print("Updating target model...")

                if self._freq_due(transition_num, self.num_envs, self.average_loss_freq) and self.losses:
                    self.transition_nums.append(self.completed_transitions)
                    self.averaged_losses.append(mean(self.losses))
                    self.losses = []

                if self._freq_due(transition_num, self.num_envs, self.log_freq):
                    recent_rewards = self.rewards[self._logged_reward_idx:]
                    self._logged_reward_idx = len(self.rewards)
                    avg_reward = f"{mean(recent_rewards):.2f}" if recent_rewards else "n/a (no episode finished yet)"
                    has_new_average = len(self.averaged_losses) > self._logged_loss_idx
                    avg_loss = f"{self.averaged_losses[-1]:.6f}" if has_new_average else "n/a (no new loss average)"
                    self._logged_loss_idx = len(self.averaged_losses)
                    print(
                        f"Finished {self.completed_transitions} transitions. Loss: {avg_loss}. "
                        f"Avg episode reward: {avg_reward}"
                    )
                    if loss_csv_path and has_new_average:
                        self._append_csv_row(loss_csv_path, [self.completed_transitions, self.averaged_losses[-1]])

                # Complete games independently of the remaining lives reported by ALE.
                finished_envs = np.flatnonzero(done)
                if len(finished_envs) > 0:
                    epsilon = self.ExploreVsExploit.get_epsilon(self.completed_transitions)
                    elapsed = self.cumulative_wall_clock_seconds + (time.time() - session_start)
                    for env_idx in finished_envs:
                        episode_num += 1
                        if episode_csv_path:
                            self._append_csv_row(
                                episode_csv_path,
                                [self.completed_transitions, episode_num, episode_rewards[env_idx], epsilon, elapsed]
                            )
                        self.rewards.append(episode_rewards[env_idx])
                        episode_rewards[env_idx] = 0

                if self.checkpoint_path and self.periodic_weights_freq is not None and self._freq_due(
                        transition_num, self.num_envs, self.periodic_weights_freq):
                    WeightsStore(self.checkpoint_path).save_snapshot(
                        self.MainModel.state_dict(), self.completed_transitions
                    )

                if self.checkpoint_path and self._freq_due(transition_num, self.num_envs, self.checkpoint_freq):
                    print(f"Checkpointing at transition {self.completed_transitions}...")
                    write_replay = self._freq_due(transition_num, self.num_envs, self.replay_checkpoint_freq)
                    # Fold elapsed time in before saving, and reset session_start, so a crash
                    # right after this checkpoint doesn't lose this segment's wall-clock time
                    # from cumulative_wall_clock_seconds on the next resume.
                    now = time.time()
                    self.cumulative_wall_clock_seconds += now - session_start
                    session_start = now
                    self.save(self.checkpoint_path, write_replay_memory=write_replay)

                curr_states = new_states
                transition_num += self.num_envs
                reset_pending = done

        self.cumulative_wall_clock_seconds += time.time() - session_start

    def close(self):
        """Release the training environment and any subprocess workers."""
        self.vec_env.close()

    @staticmethod
    def _guard_against_unrelated_run(path):
        # completed_transitions == 0 means this run wasn't resumed; a metrics CSV with data rows here
        # is from an unrelated prior run, not this one.
        if not os.path.exists(path):
            return
        with open(path, newline="") as file:
            reader = csv.reader(file)
            next(reader, None)
            has_data_row = next(reader, None) is not None
        if has_data_row:
            raise FileExistsError(
                f"'{path}' already has rows from a previous run, but this run wasn't resumed "
                "(no --resume-from). Pass --resume-from to continue that run, or point "
                "--save-path elsewhere to start a fresh one."
            )

    @staticmethod
    def _init_metrics_csv(path, header):
        if not os.path.exists(path):
            with open(path, "w", newline="") as file:
                csv.writer(file).writerow(header)

    def _append_csv_row(self, path, row):
        with open(path, "a", newline="") as file:
            csv.writer(file).writerow(row)
        self._metrics_rows[os.path.basename(path)] += 1

    def plot_history(self):
        fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(10, 3))
        ax1.set_title('Training losses')
        x_values = self.transition_nums
        y_values = self.averaged_losses
        ax1.plot(x_values, y_values)
        ax2.set_title('Training rewards')
        ax2.plot(self.rewards, 'o')
        fig.tight_layout()

    def record_evaluation(self, evaluation_score, completed_transitions=None, metric=DEFAULT_METRIC) -> bool:
        """Record the current network's mean raw full-game score on fixed evaluation seeds."""
        count = self.completed_transitions if completed_transitions is None else completed_transitions
        validate_evaluation(evaluation_score, count)
        if self.best_eval_score is not None and evaluation_score <= self.best_eval_score:
            return False
        if self.checkpoint_path:
            store = WeightsStore(self.checkpoint_path)
            if not store.record_best(self.MainModel.state_dict(), evaluation_score, count, metric):
                self._restore_best(store)
                return False
        self.best_eval_score = float(evaluation_score)
        self.best_eval_transitions = count
        return True

    def _restore_best(self, store):
        # A better evaluation may have been published after the last training checkpoint.
        best = store.best_metadata()
        if best and (self.best_eval_score is None or best["evaluation_score"] > self.best_eval_score):
            self.best_eval_score = best["evaluation_score"]
            self.best_eval_transitions = best["completed_transitions"]

    def save(self,
             path,
             write_replay_memory=True,
             ):
        """
        Publishes a complete checkpoint generation.

        Parameters:
        - path (str): The path where the data should be saved.
        - write_replay_memory (bool): Whether to save the replay memory buffer, which is the
          expensive part of a checkpoint. Set to False to skip it (see replay_checkpoint_freq).
        """

        def write_components(generation):
            self.save_model(str(generation / "model"))
            self.save_train_history(str(generation / "history"))
            with (generation / 'training_rng.pkl').open('wb') as file:
                pickle.dump(training_rng_state(), file)

        if self.checkpoint_path and Path(path).resolve() != Path(self.checkpoint_path).resolve():
            raise ValueError("Save to the configured checkpoint_path so the checkpoint includes its metrics.")

        store = CheckpointStore(path)
        store.publish(
            {
                "num_envs": self.num_envs,
                "metric_rows": self._metrics_rows.copy(),
                "training_config": asdict(self.config),
            },
            write_components,
            (lambda replay: self.save_replay_memory(str(replay))) if write_replay_memory else None,
        )

    def save_replay_memory(self, path):
        # Save replay memory
        self.ReplayMemory.save_replay_memory(path)

    def save_model(self, path):
        self.MainModel.save_model(path)
        save(self.TargetModel.get_weights(), path + '/target.pth')

    def save_train_history(self, path):
        if not os.path.exists(path):
            os.makedirs(path)
            print(f"Folder '{path}' created.")

        train_history = {
            "completed_transitions": self.completed_transitions,
            "best_eval_score": self.best_eval_score,
            "best_eval_transitions": self.best_eval_transitions,
            "averaged_losses": self.averaged_losses,
            "transition_nums": self.transition_nums,
            "losses": self.losses,
            "rewards": self.rewards,
            "logged_loss_idx": getattr(self, "_logged_loss_idx", 0),
            "cumulative_wall_clock_seconds": self.cumulative_wall_clock_seconds,
        }

        with open(path + f'/train_history_{self.completed_transitions}', 'wb') as file:
            pickle.dump(train_history, file)

    def load(self,
             path
             ):
        """
        Loads one published checkpoint generation.

        Parameters:
        - path (str): The path where the data should be saved.
        """

        store = CheckpointStore(path)
        generation, manifest = store.current()
        saved_num_envs = manifest["num_envs"]
        if saved_num_envs != self.num_envs:
            raise ValueError(
                f"Checkpoint num_envs ({saved_num_envs}) does not match requested num_envs ({self.num_envs}). "
                f"Resume with --num-envs {saved_num_envs}, or start a new run without --resume-from "
                "using a new --save-path."
            )

        self.config.check_resume(manifest['training_config'])
        print('Loading training history from disk...')
        self.load_train_history(str(generation / 'history'))
        print('Training history loaded.')
        replay_id = manifest["replay_snapshot"]
        if replay_id is None:
            self.ReplayMemory.clear()
        else:
            replay = store.replays / replay_id
            if not replay.is_dir():
                raise FileNotFoundError(f"Referenced replay snapshot '{replay_id}' is missing.")
            print('Loading replay memory from disk...')
            self.load_replay_memory(str(replay))
            print('Replay memory loaded.')
        self._replay_restored_unmarked = True
        print('Loading model weights from disk...')
        self.load_model(str(generation / 'model'))
        print('Model weights loaded.')
        if self.checkpoint_path:
            reconcile_metrics(Path(path) / "metrics", Path(self.checkpoint_path) / "metrics", manifest["metric_rows"])
            self._metrics_rows = manifest["metric_rows"].copy()
        with (generation / 'training_rng.pkl').open('rb') as file:
            restore_training_rng(pickle.load(file))

        weights = WeightsStore(path)
        if self.checkpoint_path and Path(path).resolve() != Path(self.checkpoint_path).resolve():
            destination = WeightsStore(self.checkpoint_path)
            weights.copy_best_to(destination)
            weights = destination
        self._restore_best(weights)

    def load_replay_memory(self, path):
        self.ReplayMemory.load_replay_memory(path)

    def load_model(self, path):
        if not os.path.isfile(path + '/model.pth'):
            raise FileNotFoundError(f"Missing main model state at '{path}/model.pth'.")
        try:
            target_weights = load(path + '/target.pth', map_location=self.TargetModel.device)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing target model state at '{path}/target.pth'.") from error
        self.MainModel.load_model(path)
        self.TargetModel.set_weights(target_weights)

    def load_train_history(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Training history directory '{path}' does not exist.")

        matches = glob.glob(os.path.join(path, 'train_history_*'))
        if not matches:
            raise FileNotFoundError(f"No train_history_* file found in '{path}'.")

        # Filename embeds completed transitions so repeated saves accumulate here.
        latest_match = max(matches, key=lambda p: int(p.rsplit('_', 1)[-1]))

        train_history = {}
        with open(latest_match, 'rb') as file:
            train_history = pickle.load(file)

        self.losses = train_history["losses"]
        self.averaged_losses = train_history["averaged_losses"]
        self.transition_nums = train_history["transition_nums"]
        self.rewards = train_history["rewards"]
        self._logged_loss_idx = train_history.get("logged_loss_idx", len(self.averaged_losses))
        # Reset the log-print cursor to the end of the restored history, so the first log line
        # after resuming averages only newly-finished episodes, not the whole pre-resume history.
        self._logged_reward_idx = len(self.rewards)
        # .get(..., 0.0) for backward compatibility with pickles saved before this field existed.
        self.cumulative_wall_clock_seconds = train_history.get("cumulative_wall_clock_seconds", 0.0)

        self.completed_transitions = train_history["completed_transitions"]
        self.best_eval_score = train_history.get("best_eval_score")
        self.best_eval_transitions = train_history.get("best_eval_transitions")
