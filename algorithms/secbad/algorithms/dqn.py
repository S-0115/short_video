import math

import torch
import torch.nn as nn
import torch.optim as optim


from algorithms.secbad.utils import helpers as utl

class DQN:
    def __init__(self,
                 args,
                 q_net,
                 target_q_net,
                 gamma,
                 lr,
                 target_update_interval,
                 eps,
                 get_iter_idx,
                 train_steps,
                 policy_anneal_lr):

        self.args = args
        self.device = args.device
        self.q_net = q_net
        self.target_q_net = target_q_net

        self.target_q_net.load_state_dict(self.q_net.state_dict())

        self.epsilon_decay_steps = args.epsilon_decay_steps

        self.optimiser = optim.Adam(q_net.parameters(), lr=lr, eps=eps)

        self.get_iter_idx = get_iter_idx
        self.num_updates = int(args.num_frames) // args.policy_num_steps // args.num_processes

        self.loss_fn = nn.MSELoss()

        self.update_step = 0

        self.policy_anneal_lr = policy_anneal_lr
        if policy_anneal_lr:
            def lam(f): return 1 - f / train_steps
            self.lr_scheduler = optim.lr_scheduler.LambdaLR(
                self.optimiser, lr_lambda=lam)

        self.gamma = gamma
        self.target_update_interval = target_update_interval
        self.tau = 0.5

    def update(self, policy_storage, rollout_storage, encoder):
        """
        replay buffer must return:
        state, action, reward, next_state, done, mask, next_mask, latent, next_latent
        """

        self.q_net.update_rms(
            args=self.args, policy_storage=policy_storage)
        self.target_q_net.update_rms(
            args=self.args, policy_storage=policy_storage)

        for i in range(4):
            prev_obs, next_obs, prev_obs_policy, next_obs_policy, n_rewards, actions, mask, n_mask, rewards, r_t, dones = rollout_storage.get_batch_dqn(
                batchsize=10)

            # 归一化reward
            rewards = rewards / 100.

            prev_obs = prev_obs.detach()
            next_obs = next_obs.detach()
            prev_obs_policy = prev_obs_policy.detach()
            next_obs_policy = next_obs_policy.detach()

            latent_mean_prev_obs, latent_logvar_prev_obs, _ = encoder(
                                                            states=prev_obs.to(self.device),
                                                            hidden_state=None,
                                                            r_t=r_t.to(self.device)
                                                            )

            latent_prev_obs = torch.cat((latent_mean_prev_obs, latent_logvar_prev_obs), dim=-1)

            if prev_obs is not None:
                latent_prev_obs = latent_prev_obs.detach()

            latent_mean_next_obs, latent_logvar_next_obs, _ = encoder(
                                                            states=next_obs.to(self.device),
                                                            hidden_state=None,
                                                            r_t=r_t.to(self.device)
                                                            )

            latent_next_obs = torch.cat((latent_mean_next_obs, latent_logvar_next_obs), dim=-1)

            if next_obs is not None:
                latent_next_obs = latent_next_obs.detach()


            if mask is not None:
                mask = mask.detach()

            if n_mask is not None:
                n_mask = n_mask.detach()

            if actions is not None:
                actions = actions.detach()
            # -------- Q(s,a) --------
            q = self.q_net(prev_obs_policy.to(self.device), latent_prev_obs.to(self.device))
            # print(q.mean(), q.max(), q.min())
            q_sa = q.gather(2, actions.long().to(self.device))

            # -------- TD target (MASKED) --------
            with torch.no_grad():
                target_q_next = self.target_q_net(next_obs_policy.to(self.device), latent_next_obs.to(self.device))

                target_q_next = target_q_next.masked_fill(n_mask.to(self.device) == 0., -math.inf)

                max_q_next = target_q_next.max(dim=-1, keepdim=True)[0]

                # print("max_q_next:", max_q_next.min(), max_q_next.max())
                target = rewards.to(self.device) + self.gamma * max_q_next * (1 - dones).to(self.device)
                # print(target.mean(), target.max(), target.min())
            loss = self.loss_fn(q_sa, target)

            # print("Q max:", q_sa.mean().item(), q_sa.max().item())
            # print("target max:", target.mean().item(), target.max().item())

            print(f'loss: {loss}')

            self.optimiser.zero_grad()
            loss.backward()
            self.optimiser.step()

            # -------- target net --------
            self.update_step += 1
            if self.update_step % self.target_update_interval == 0:
                for param, target_param in zip(self.q_net.parameters(), self.target_q_net.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        if self.policy_anneal_lr:
            self.lr_scheduler.step()


    def act(self, state, latent, mask, deterministic=False):
        # return self.actor_critic.act(state=state, latent=latent, belief=belief, task=task, deterministic=deterministic)
        if deterministic:
            epsilon = -1.
        else:
            epsilon_start = 1.0
            epsilon_end = 0.01
            decay_steps = max(1, self.epsilon_decay_steps)
            decay_epsilon = (epsilon_end / epsilon_start) ** (1.0 / decay_steps)
            step = self.get_iter_idx()
            epsilon = max(epsilon_end, epsilon_start * decay_epsilon ** step)

        return self.q_net.act(state, latent, mask, epsilon=epsilon)