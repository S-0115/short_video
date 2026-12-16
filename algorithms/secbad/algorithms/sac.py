# algorithms/secbad/sac.py
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch import nn
from torch.distributions import Categorical

from algorithms.secbad.utils import helpers as utl

class SAC:
    ''' 处理离散动作的SAC算法 '''
    def __init__(self,
                 args,
                 dim_state,
                 num_feature,
                 dim_latent,
                 hidden_layers,
                 activation_function,
                 dim_action,
                 actor_lr,
                 critic_lr,
                 alpha_lr,
                 target_entropy,
                 tau,
                 gamma):

        self.args = args
        self.device = args.device

        self.actor = PolicyNet(dim_state, num_feature, dim_latent, dim_action,
                               hidden_layers, activation_function,
                               args).to(self.device)  # 策略网络
        self.critic_1 = QValueNet(dim_state, num_feature, dim_latent, dim_action,
                               hidden_layers, activation_function,
                               args).to(self.device)  # q1
        self.critic_2 = QValueNet(dim_state, num_feature, dim_latent, dim_action,
                               hidden_layers, activation_function,
                               args).to(self.device)  # q2
        self.target_critic_1 = QValueNet(dim_state, num_feature, dim_latent, dim_action,
                               hidden_layers, activation_function,
                               args).to(self.device)  # target q1
        self.target_critic_2 = QValueNet(dim_state, num_feature, dim_latent, dim_action,
                               hidden_layers, activation_function,
                               args).to(self.device)  # target q2
        # 令目标Q网络的初始参数和Q网络一样
        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=actor_lr)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(),
                                                   lr=critic_lr)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(),
                                                   lr=critic_lr)

        # 使用alpha的log值,可以使训练结果比较稳定
        self.log_alpha = torch.tensor(np.log(0.01), requires_grad=True)
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha],
                                                    lr=alpha_lr)

        self.target_entropy = -3.4  # 目标熵的大小
        self.gamma = 0.98
        self.tau = 0.005

        self.update_step = 0
        self.target_update_interval = 1

    def act(self, state, latent, mask, deterministic):
        
        probs = self.actor(state, latent, mask)

        action_dist = Categorical(probs=probs)

        if deterministic:
            action = action_dist.logits.argmax(dim=-1, keepdim=True).unsqueeze(-1)
        else:
            action = action_dist.sample().unsqueeze(-1)

        return action

    def soft_update(self, net, target_net):
        for param_target, param in zip(target_net.parameters(),
                                       net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) +
                                    param.data * self.tau)

    def update(self, policy_storage, rollout_storage, encoder):

        self.actor.update_rms(
            args=self.args, policy_storage=policy_storage)
        self.critic_1.update_rms(
            args=self.args, policy_storage=policy_storage)
        self.critic_2.update_rms(
            args=self.args, policy_storage=policy_storage)
        self.target_critic_1.update_rms(
            args=self.args, policy_storage=policy_storage)
        self.target_critic_2.update_rms(
            args=self.args, policy_storage=policy_storage)

        for i in range(4):
            prev_obs, next_obs, prev_obs_policy, next_obs_policy, n_rewards, actions, mask, n_mask, rewards, r_t, dones = rollout_storage.get_batch_dqn(
                batchsize=10)

            rewards = rewards / 100
            # print(rewards.mean(), rewards.max(), rewards.min())

            latent_mean_prev_obs, latent_logvar_prev_obs, _ = encoder(
                states=prev_obs.to(self.device),
                hidden_state=None,
                r_t=r_t.to(self.device)
            )

            latent_prev_obs = torch.cat((latent_mean_prev_obs, latent_logvar_prev_obs), dim=-1)

            if prev_obs is not None:
                prev_obs = prev_obs.detach()
                latent_prev_obs = latent_prev_obs.detach()

            latent_mean_next_obs, latent_logvar_next_obs, _ = encoder(
                states=next_obs.to(self.device),
                hidden_state=None,
                r_t=r_t.to(self.device)
            )

            latent_next_obs = torch.cat((latent_mean_next_obs, latent_logvar_next_obs), dim=-1)

            if next_obs is not None:
                next_obs = next_obs.detach()
                latent_next_obs = latent_next_obs.detach()

            if mask is not None:
                mask = mask.detach()

            if n_mask is not None:
                n_mask = n_mask.detach()

            if actions is not None:
                actions = actions.detach()

            # 更新两个Q网络
            with torch.no_grad():
                next_probs = self.actor(next_obs_policy.to(self.device), latent_next_obs.to(self.device), n_mask.to(self.device))

                next_log_probs = torch.log(next_probs + 1e-8)

                # print(next_probs, next_log_probs)
                target_q1_value = self.target_critic_1(next_obs_policy.to(self.device), latent_next_obs.to(self.device))
                target_q2_value = self.target_critic_2(next_obs_policy.to(self.device), latent_next_obs.to(self.device))

                target_q_value = torch.min(target_q1_value, target_q2_value)  # [batch, action_dim]
                # 关键：期望价值 = sum(probs * (Q - alpha * log_prob))
                target_value = torch.sum(
                    next_probs * (target_q_value - self.log_alpha.exp() * next_log_probs),
                    dim=-1,
                    keepdim=True
                )
                # print(rewards.shape, target_q.shape, dones.shape)
                y = rewards.to(self.device) + self.gamma * target_value * (1 - dones.to(self.device))
                # print(target_value.mean(), target_value.max(), target_value.min())
                # print(rewards.mean(), rewards.max(), rewards.min())

            q1 = self.critic_1(prev_obs_policy.to(self.device), latent_prev_obs.to(self.device))
            # print(q1.shape, actions.shape)
            q1_sa = q1.gather(2, actions.long().to(self.device))
            # print(q1_sa.shape, y.shape)
            critic_1_loss = torch.mean(F.mse_loss(q1_sa, y))
            # print(critic_1_loss, q1_sa, td_target)

            q2 = self.critic_2(prev_obs_policy.to(self.device), latent_prev_obs.to(self.device))
            q2_sa = q2.gather(2, actions.long().to(self.device))
            critic_2_loss = torch.mean(F.mse_loss(q2_sa, y))

            self.critic_1_optimizer.zero_grad()
            critic_1_loss.backward()
            self.critic_1_optimizer.step()
            self.critic_2_optimizer.zero_grad()
            critic_2_loss.backward()
            self.critic_2_optimizer.step()


            # 更新策略网络
            self.actor_optimizer.zero_grad()
            probs = self.actor(prev_obs_policy.to(self.device), latent_prev_obs.to(self.device), mask.to(self.device))

            log_probs = torch.log(probs + 1e-8)

            entropy = -torch.sum(probs * log_probs, dim=-1, keepdim=True)

            q1_value = self.critic_1(prev_obs_policy.to(self.device), latent_prev_obs)
            q2_value = self.critic_2(prev_obs_policy.to(self.device), latent_prev_obs)

            min_qvalue = torch.min(q1_value, q2_value) # 直接根据概率计算期望
            # print(probs, q1_value, q2_value)
            actor_loss = torch.mean(
                torch.sum(probs * (self.log_alpha.exp() * log_probs - min_qvalue), dim=-1)
            )
            # print(f'min_qvalue: {min_qvalue.mean()} {min_qvalue.min()} {min_qvalue.max()}')
            # print(self.log_alpha, entropy, min_qvalue)

            actor_loss.backward()
            self.actor_optimizer.step()

            # 更新alpha值
            alpha_loss = -torch.mean(self.log_alpha.exp() * (entropy - self.target_entropy).detach())
            # alpha_loss = -torch.mean(self.log_alpha * (log_probs - self.target_entropy).detach())

            self.log_alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.log_alpha_optimizer.step()

            print(f'actor_loss :{actor_loss} alpha_loss :{alpha_loss} critic1_loss :{critic_1_loss} critic2_loss :{critic_2_loss}')

            print(
                "alpha:", self.log_alpha.exp().item(),
                "log_prob:", log_probs.mean().item(),
                "alpha*log_prob:", (self.log_alpha.exp() * log_probs).mean().item(),
                "Q:", min_qvalue.mean().item(),
            )
            print(probs.max())

            self.update_step += 1
            if self.update_step % self.target_update_interval == 0:
                self.soft_update(self.critic_1, self.target_critic_1)
                self.soft_update(self.critic_2, self.target_critic_2)

class PolicyNet(torch.nn.Module):
    def __init__(self,
                 dim_state,
                 num_feature,
                 dim_latent,
                 dim_action,
                 hidden_layers,
                 activation_function,
                 args
                 ):
        super(PolicyNet, self).__init__()

        self.device = args.device

        if activation_function == 'tanh':
            self.activation_function = nn.Tanh()
        elif activation_function == 'relu':
            self.activation_function = nn.ReLU()
        elif activation_function == 'leaky-relu':
            self.activation_function = nn.LeakyReLU()
        else:
            raise ValueError

        self.args = args

        self.pass_state_to_policy = args.pass_state_to_policy
        self.pass_latent_to_policy = args.pass_latent_to_policy

        self.norm_state = self.args.norm_state_for_policy and (
            dim_state is not None)
        if self.pass_state_to_policy and self.norm_state:
            self.state_rms = utl.RunningMeanStd(self.device, shape=(num_feature, dim_state))
        self.norm_latent = self.args.norm_latent_for_policy and (
            dim_latent is not None)
        if self.pass_latent_to_policy and self.norm_latent:
            self.latent_rms = utl.RunningMeanStd(self.device, shape=(dim_latent,))

        curr_input_dim = dim_state * int(self.pass_state_to_policy) + \
            dim_latent * int(self.pass_latent_to_policy)

        # initialise encoders for separate inputs
        self.use_state_encoder = self.args.state_embedding_dim is not None
        if self.pass_state_to_policy and self.use_state_encoder:
            self.state_encoder = utl.FeatureExtractor_State(
                self.args.num_feature, dim_state, self.args.state_embedding_dim, self.activation_function)
            curr_input_dim = curr_input_dim - dim_state + \
                self.args.state_embedding_dim * self.args.num_feature
        self.use_latent_encoder = self.args.latent_embedding_dim is not None
        if self.pass_latent_to_policy and self.use_latent_encoder:
            self.latent_encoder = utl.FeatureExtractor(
                dim_latent, self.args.latent_embedding_dim, self.activation_function)
            curr_input_dim = curr_input_dim - dim_latent + \
                self.args.latent_embedding_dim

        hidden_layers = [int(h) for h in hidden_layers]
        self.actor_layers = nn.ModuleList()
        for i in range(len(hidden_layers)):
            fc = nn.Linear(curr_input_dim, hidden_layers[i])
            self.actor_layers.append(fc)
            curr_input_dim = hidden_layers[i]

        self.output_layer = nn.Linear(curr_input_dim, dim_action)

    def forward(self, state, latent, mask):
        if state is not None:
            state = state.clone()
        if latent is not None:
            latent = latent.clone()
        if mask is not None:
            mask = mask.clone()

        # print(state.device, latent.device)
        # print('>=' * 10)
        # print(state.shape, latent.shape)
        # print(state.shape)
        # print(state)
        if self.pass_state_to_policy:
            if self.norm_state:
                mean_state = self.state_rms.mean.detach()
                var_state = self.state_rms.var.detach()
                state = (state - mean_state) / torch.sqrt(var_state + 1e-4)
            if self.use_state_encoder:
                state = self.state_encoder(state)
                # assert torch.isfinite(state).all(), "state encoder 导致的"
        else:
            state = torch.zeros(0, ).to(self.device)

        if self.pass_latent_to_policy:
            if self.norm_latent:
                mean_latent = self.latent_rms.mean.detach()
                var_latent  = self.latent_rms.var.detach()
                latent = (latent - mean_latent) / torch.sqrt(var_latent + 1e-4)
            if self.use_latent_encoder:
                latent = self.latent_encoder(latent)
        else:
            latent = torch.zeros(0, ).to(self.device)

        h = torch.cat((state, latent), dim=-1)

        for i in range(len(self.actor_layers)):
            h = self.actor_layers[i](h)
            h = self.activation_function(h)
        output = self.output_layer(h)

        if mask is not None:
            output = output.masked_fill(mask == 0, -float('inf'))

        return F.softmax(output.clone(), dim=-1)

    def update_rms(self, args, policy_storage):
        """ Update normalisation parameters for inputs with current data """
        with torch.no_grad():
            if self.pass_state_to_policy and self.norm_state:
                self.state_rms.update(policy_storage.prev_state[:-1])
            if self.pass_latent_to_policy and self.norm_latent:
                latent = utl.get_latent_for_policy(args,
                                                   torch.cat(
                                                       policy_storage.latent_mean[:-1]),
                                                   torch.cat(
                                                       policy_storage.latent_logvar[:-1])
                                                   )
                latent = latent.clone()
                # print(f'latent shape is {latent.shape}')
                self.latent_rms.update(latent)


class QValueNet(torch.nn.Module):
    def __init__(self,
                 dim_state,
                 num_feature,
                 dim_latent,
                 dim_action,
                 hidden_layers,
                 activation_function,
                 args
                 ):
        super(QValueNet, self).__init__()

        self.device = args.device

        if activation_function == 'tanh':
            self.activation_function = nn.Tanh()
        elif activation_function == 'relu':
            self.activation_function = nn.ReLU()
        elif activation_function == 'leaky-relu':
            self.activation_function = nn.LeakyReLU()
        else:
            raise ValueError

        self.args = args

        self.pass_state_to_policy = args.pass_state_to_policy
        self.pass_latent_to_policy = args.pass_latent_to_policy

        self.norm_state = self.args.norm_state_for_policy and (
            dim_state is not None)
        if self.pass_state_to_policy and self.norm_state:
            self.state_rms = utl.RunningMeanStd(self.device, shape=(num_feature, dim_state))
        self.norm_latent = self.args.norm_latent_for_policy and (
            dim_latent is not None)
        if self.pass_latent_to_policy and self.norm_latent:
            self.latent_rms = utl.RunningMeanStd(self.device, shape=(dim_latent,))

        curr_input_dim = dim_state * int(self.pass_state_to_policy) + \
            dim_latent * int(self.pass_latent_to_policy)

        # initialise encoders for separate inputs
        self.use_state_encoder = self.args.state_embedding_dim is not None
        if self.pass_state_to_policy and self.use_state_encoder:
            self.state_encoder_actor = utl.FeatureExtractor_State(
                self.args.num_feature, dim_state, self.args.state_embedding_dim, self.activation_function)
            self.state_encoder_critic = utl.FeatureExtractor_State(
                self.args.num_feature, dim_state, self.args.state_embedding_dim, self.activation_function)
            curr_input_dim = curr_input_dim - dim_state + \
                self.args.state_embedding_dim * self.args.num_feature
        self.use_latent_encoder = self.args.latent_embedding_dim is not None
        if self.pass_latent_to_policy and self.use_latent_encoder:
            self.latent_encoder_actor = utl.FeatureExtractor(
                dim_latent, self.args.latent_embedding_dim, self.activation_function)
            self.latent_encoder_critic = utl.FeatureExtractor(
                dim_latent, self.args.latent_embedding_dim, self.activation_function)
            curr_input_dim = curr_input_dim - dim_latent + \
                self.args.latent_embedding_dim

        hidden_layers = [int(h) for h in hidden_layers]
        self.actor_layers = nn.ModuleList()
        for i in range(len(hidden_layers)):
            fc = nn.Linear(curr_input_dim, hidden_layers[i])
            self.actor_layers.append(fc)
            curr_input_dim = hidden_layers[i]

        self.output_layer = nn.Linear(curr_input_dim, dim_action)

    def forward(self, state, latent):

        if state is not None:
            state = state.clone()
        if latent is not None:
            latent = latent.clone()

        # print(state.device, latent.device)
        # print('>=' * 10)
        # print(state.shape, latent.shape)
        # print(state.shape)
        # print(state)
        if self.pass_state_to_policy:
            if self.norm_state:
                mean_state = self.state_rms.mean.detach()
                var_state = self.state_rms.var.detach()
                state = (state - mean_state) / torch.sqrt(var_state + 1e-4)
            if self.use_state_encoder:
                state = self.state_encoder_actor(state)
                # assert torch.isfinite(state).all(), "state encoder 导致的"
        else:
            state = torch.zeros(0, ).to(self.device)

        if self.pass_latent_to_policy:
            if self.norm_latent:
                mean_latent = self.latent_rms.mean.detach()
                var_latent  = self.latent_rms.var.detach()
                latent = (latent - mean_latent) / torch.sqrt(var_latent + 1e-4)
            if self.use_latent_encoder:
                latent = self.latent_encoder_actor(latent)
        else:
            latent = torch.zeros(0, ).to(self.device)

        h = torch.cat((state, latent), dim=-1)

        for i in range(len(self.actor_layers)):
            h = self.actor_layers[i](h)
            h = self.activation_function(h)

        output = self.output_layer(h)

        return output

    def update_rms(self, args, policy_storage):
        """ Update normalisation parameters for inputs with current data """
        with torch.no_grad():
            if self.pass_state_to_policy and self.norm_state:
                self.state_rms.update(policy_storage.prev_state[:-1])
            if self.pass_latent_to_policy and self.norm_latent:
                latent = utl.get_latent_for_policy(args,
                                                   torch.cat(
                                                       policy_storage.latent_mean[:-1]),
                                                   torch.cat(
                                                       policy_storage.latent_logvar[:-1])
                                                   )
                latent = latent.clone()
                # print(f'latent shape is {latent.shape}')
                self.latent_rms.update(latent)