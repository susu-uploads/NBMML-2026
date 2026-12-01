# Исходные данные, VAE1D и vae_loss из student.py практики 2.
# Выделены без изменения исполняемого кода; остальные разделы не запускаются.
import numpy as np
import torch
from torch import nn

data_raw = np.array([
    173, 179, 176, 178, 170, 182, 181, 177, 182, 182,
    170, 177, 181, 177, 176, 182, 179, 180, 179, 185,
    180, 178, 181, 180, 171, 182, 174, 179, 179, 180,
    180, 172, 177, 181, 180, 180, 180, 177, 184, 185,
    188, 187, 184, 186, 177, 188, 193, 177, 186, 188
], dtype=np.float32)


class VAE1D(nn.Module):
    """
    Вариационный автоэнкодер для одномерных данных.

    Архитектура:
      Энкодер: input(1) -> Linear(16) -> Linear(8) -> [mu(2), logvar(2)]
      Декодер: latent(2) -> Linear(8) -> Linear(16) -> output(1)

    Принцип работы:
      1. Энкодер получает значение x и сжимает его в латентное пространство,
         описываемое двумя числами: mu (среднее) и logvar (логарифм дисперсии).
      2. Из этого распределения сэмплируется точка z с помощью
         "трюка репараметризации": z = mu + sigma * epsilon,
         где epsilon ~ N(0, 1).
      3. Декодер восстанавливает значение из z.
    """

    def __init__(self):
        super(VAE1D, self).__init__()

        # Энкодер: сжимает вход (1 число) в латентное пространство (2 числа)
        self.encoder = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(8, 2)       # среднее латентного распределения
        self.fc_logvar = nn.Linear(8, 2)   # логарифм дисперсии

        # Декодер: восстанавливает значение из латентного пространства
        self.decoder = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()  # выход в [0, 1], т.к. данные нормализованы
        )

    def encode(self, x):
        """Кодирование входа в латентное распределение (mu, logvar)."""
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        """
        Трюк репараметризации: позволяет градиентам проходить через
        случайную выборку. Без него сеть нельзя обучить методом обратного
        распространения ошибки.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """Декодирование из латентного пространства в значение данных."""
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon_x, x, mu, logvar):
    """
    recon_x: восстановленные значения
    x:       исходные значения
    mu:      среднее латентного распределения
    logvar:  логарифм дисперсии латентного распределения
    """
    # MSE — среднеквадратичная ошибка реконструкции
    MSE = nn.functional.mse_loss(recon_x, x, reduction='sum')

    # KL-дивергенция — мера отличия латентного распределения от N(0, 1)
    # Формула: -0.5 * Σ (1 + logvar - mu² - exp(logvar))
    KL = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return MSE + KL
