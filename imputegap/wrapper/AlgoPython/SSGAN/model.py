# ===============================================================================================================
# SOURCE: implemented from the paper, not from the authors' released code
#   Miao, X., Wu, Y., Wang, J., Gao, Y., Mao, X., & Yin, J. (2021). Generative Semi-supervised Learning for
#   Multivariate Time Series Imputation. Proceedings of the AAAI Conference on Artificial Intelligence, 35(10),
#   8983-8991. https://ojs.aaai.org/index.php/AAAI/article/view/17086
#   Released code: https://github.com/zjuwuyy-DL/Generative-Semi-supervised-Learning-for-Multivariate-Time-Series-Imputation
#
# WHY NOT THE RELEASED CODE: in the released code the discriminator and the classifier send no gradient to the
#   generator, so it trains as a plain BRITS model. This file follows the paper's equations instead.
#
# This module only holds the model and its training step. It works on batches in the BRITS layout
# (see recovSSGAN.make_batch) and knows nothing about matrices or the library around it.
# Where the paper is silent, the choice is marked "CHOICE".
# ===============================================================================================================
"""SSGAN model core (Miao et al., AAAI 2021).

Paper, used as specified:
  * BiRNN cell, Eq. 1: gamma_t = exp(-max(0, W_g delta_t + b_g)); xbar_t = W_x h_{t-1} + b_x;
    xhat_t = m_t*x_t + (1-m_t)*xbar_t; h_t = sigmoid(W_h(gamma_t*h_{t-1}) + U_h xhat_t + b_h)
  * Generator loss, Eq. 2: L_G = 1/n (L(X,Xbar) + L(X,Xbar') + L(Xbar,Xbar'))
                               + alpha E[(1-M) log(1 - D(Xhat,R))] + beta L_C(y, Xhat),
    L(.,.) = M * mean absolute error; Xhat = M*X + (1-M)*(Xbar+Xbar')/2
  * Temporal reminder, Eq. 3: R = K*M + 0.5(1-K), reminder rate 0.8; K drawn once per sample "in each
    training epoch" and reused for every step of that epoch
  * Discriminator: BiRNN layer + fully connected layer on concat(Xhat, R), one probability per
    entry, Mhat = (Mbar + Mbar')/2, L_D = -E[M log Mhat + (1-M) log(1-Mhat)]
  * Classifier: shares the BiRNN layer with the discriminator, plus a fully connected layer;
    C(X) = 1/2 (softmax(f(mean_t h_t)) + softmax(f(mean_t h'_t))), cross-entropy loss (Eq. 4)
  * Self-training on unlabelled samples (only active when some samples are unlabelled)
  * alpha = beta = 5, Adam, lr 0.001, hidden 64, dropout 0.5, 30 epochs, classifier pre-trained
    5 epochs, generator updated once per 5 discriminator steps
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


# ---------------------------------------------------------------- generator: BiRNN cell of Eq. 1
class RNNDirection(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.hidden = hidden
        self.decay = nn.Linear(n_features, hidden)      # W_gamma, b_gamma
        self.hist = nn.Linear(hidden, n_features)       # W_x, b_x
        self.W_h = nn.Linear(hidden, hidden)            # W_h, b_h
        self.U_h = nn.Linear(n_features, hidden, bias=False)

    def forward(self, x, m, d):
        h = x.new_zeros(x.size(0), self.hidden)
        xbars, rec = [], 0.0
        for t in range(x.size(1)):
            gamma = torch.exp(-F.relu(self.decay(d[:, t])))
            xbar = self.hist(h)
            xhat = m[:, t] * x[:, t] + (1 - m[:, t]) * xbar
            rec = rec + (torch.abs(x[:, t] - xbar) * m[:, t]).sum() / (m[:, t].sum() + EPS)
            h = torch.sigmoid(self.W_h(gamma * h) + self.U_h(xhat))
            xbars.append(xbar)
        return torch.stack(xbars, 1), rec


class Generator(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.f, self.b = RNNDirection(n_features, hidden), RNNDirection(n_features, hidden)

    def forward(self, batch):
        fw, bw = batch['forward'], batch['backward']
        x, m = fw['values'], fw['masks']
        xbar_f, rec_f = self.f(x, m, fw['deltas'])
        xbar_b, rec_b = self.b(bw['values'], bw['masks'], bw['deltas'])
        xbar_b = xbar_b.flip(1)                        # back to forward time order
        n = x.size(1)
        rec_fb = sum((torch.abs(xbar_f[:, t] - xbar_b[:, t]) * m[:, t]).sum() / (m[:, t].sum() + EPS)
                     for t in range(n))
        rec_loss = (rec_f + rec_b + rec_fb) / n       # Eq. 2, first line
        xhat = m * x + (1 - m) * (xbar_f + xbar_b) / 2
        return xhat, rec_loss


# ---------------------------------------------------------------- discriminator + classifier (shared BiRNN)
class SharedDirection(nn.Module):
    """Eq. 1 recurrence on concat(Xhat, R). CHOICE: no time decay here. The time lags are computed
    from the full mask M, so feeding them would reveal M to the discriminator and defeat R."""
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.hidden = hidden
        self.W_h = nn.Linear(hidden, hidden)
        self.U_h = nn.Linear(2 * n_features, hidden, bias=False)

    def forward(self, u):
        h = u.new_zeros(u.size(0), self.hidden)
        hs = []
        for t in range(u.size(1)):
            h = torch.sigmoid(self.W_h(h) + self.U_h(u[:, t]))
            hs.append(h)
        return torch.stack(hs, 1)


class DiscClassifier(nn.Module):
    def __init__(self, n_features, hidden=64, n_classes=2, dropout=0.5):
        super().__init__()
        self.f, self.b = SharedDirection(n_features, hidden), SharedDirection(n_features, hidden)
        self.d_head = nn.Linear(hidden, n_features)      # W_x^D, b_x^D
        self.c_head = nn.Linear(hidden, n_classes)
        self.drop = nn.Dropout(dropout)                  # CHOICE: dropout before the classifier head

    def hidden(self, xhat, r):
        u = torch.cat([xhat, r], dim=2)
        return self.f(u), self.b(u.flip(1)).flip(1)

    def discriminate(self, xhat, r):
        hf, hb = self.hidden(xhat, r)
        # CHOICE: sigmoid on each direction's output before averaging, so Mhat is a probability
        return (torch.sigmoid(self.d_head(hf)) + torch.sigmoid(self.d_head(hb))) / 2

    def classify(self, xhat, r):
        hf, hb = self.hidden(xhat, r)
        pf = F.softmax(self.c_head(self.drop(hf.mean(1))), dim=1)
        pb = F.softmax(self.c_head(self.drop(hb.mean(1))), dim=1)
        return (pf + pb) / 2


def draw_k(n, steps, features, rate=0.8):
    """Eq. 3: K for all n training samples, drawn once "in each training epoch" (paper)."""
    return (torch.rand(n, steps, features) < rate).float()


def reminder(m, k):
    """Eq. 3: R = K*M + 0.5(1-K). k = this batch's rows of the epoch's K (draw_k)."""
    return k * m + 0.5 * (1 - k)


def class_loss(probs, labels, weight):
    nll = -torch.log(probs.gather(1, labels.view(-1, 1)).squeeze(1) + EPS)
    return (nll * weight).sum() / (weight.sum() + EPS)


def targets(dc, xhat, r, batch, fraction=0.5):
    """Labels and weights for the classifier: true labels where labelled; self-training gives
    pseudo-labels to the most confident fraction of unlabelled samples.
    CHOICE: fraction = 0.5; the paper says "a fraction ... with largest predicted confidences" without a number."""
    labels, weight = batch['labels'].clone(), batch['labeled'].clone()
    unl = (weight == 0).nonzero().flatten()
    if len(unl) > 0:
        with torch.no_grad():
            p = dc.classify(xhat[unl], r[unl])
        conf, pred = p.max(1)
        top = unl[conf.argsort(descending=True)[:int(fraction * len(unl))]]
        labels[top] = pred[conf.argsort(descending=True)[:len(top)]]
        weight[top] = 1.0
    return labels, weight


# ---------------------------------------------------------------- training
def train(G, DC, loader, n_samples, n_steps, epochs=30, alpha=5.0, beta=5.0, lr=1e-3, d_steps=5, pretrain=5,
          reminder_rate=0.8, self_train_fraction=0.5, on_epoch=None):
    """Train G (and D/C when alpha/beta > 0) as in the paper.

    loader yields batches in the BRITS layout with 'idx' = the sample's row in [0, n_samples), used to pick
    its row of the epoch's K. on_epoch(ep, stats) is called after every epoch with the mean losses
    {'L_rec', 'L_D', 'L_C'} over the batches.
    K is drawn on the CPU (the same random stream on every device) and moved to the batch's device.
    """
    n_features = G.f.hist.out_features
    opt_G = torch.optim.Adam(G.parameters(), lr=lr)
    opt_D = torch.optim.Adam(list(DC.f.parameters()) + list(DC.b.parameters()) + list(DC.d_head.parameters()), lr=lr)
    opt_C = torch.optim.Adam(list(DC.f.parameters()) + list(DC.b.parameters()) + list(DC.c_head.parameters()), lr=lr)
    use_d, use_c = alpha > 0, beta > 0

    def batch_reminder(K, batch):
        m = batch['forward']['masks']
        return m, reminder(m, K[batch['idx'].cpu()].to(m.device))

    if use_c:   # classifier pre-trained for `pretrain` epochs, on the (untrained) generator's imputations
        for _ in range(pretrain):
            K = draw_k(n_samples, n_steps, n_features, reminder_rate)   # one K per sample for this epoch
            for batch in loader:
                m, r = batch_reminder(K, batch)
                with torch.no_grad():
                    xhat, _ = G(batch)
                labels, w = targets(DC, xhat, r, batch, self_train_fraction)
                loss = class_loss(DC.classify(xhat, r), labels, w)
                opt_C.zero_grad()
                loss.backward()
                opt_C.step()

    for ep in range(epochs):
        s_rec = s_d = s_c = 0.0
        K = draw_k(n_samples, n_steps, n_features, reminder_rate)       # one K per sample for this epoch (paper)
        for batch in loader:
            m, r = batch_reminder(K, batch)      # the same R in every D, C and G step of this batch
            with torch.no_grad():
                xhat_fixed, _ = G(batch)
            if use_d:      # discriminator: d_steps steps per generator step
                for _ in range(d_steps):
                    mhat = DC.discriminate(xhat_fixed, r)
                    l_d = -(m * torch.log(mhat + EPS) + (1 - m) * torch.log(1 - mhat + EPS)).mean()
                    opt_D.zero_grad()
                    l_d.backward()
                    opt_D.step()
                s_d += l_d.item()
            if use_c:      # classifier on the generator's imputations
                labels, w = targets(DC, xhat_fixed, r, batch, self_train_fraction)
                l_c = class_loss(DC.classify(xhat_fixed, r), labels, w)
                opt_C.zero_grad()
                l_c.backward()
                opt_C.step()
                s_c += l_c.item()
            # generator with the newly updated, fixed discriminator and classifier (Eq. 2)
            xhat, l_rec = G(batch)
            loss = l_rec
            if use_d:
                mhat = DC.discriminate(xhat, r)
                loss = loss + alpha * ((1 - m) * torch.log(1 - mhat + EPS)).mean()
            if use_c:
                labels, w = targets(DC, xhat.detach(), r, batch, self_train_fraction)
                loss = loss + beta * class_loss(DC.classify(xhat, r), labels, w)
            opt_G.zero_grad()
            opt_D.zero_grad()
            opt_C.zero_grad()
            loss.backward()
            opt_G.step()
            s_rec += l_rec.item()
        if on_epoch is not None:
            nb = len(loader)
            on_epoch(ep, {'L_rec': s_rec / nb, 'L_D': s_d / nb, 'L_C': s_c / nb})
