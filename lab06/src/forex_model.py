import torch
import torch.nn as nn


class ForexAutoencoder(nn.Module):

    def __init__(self, input_features=3):
        super(ForexAutoencoder, self).__init__()

        # Encoder: learns important price patterns
        self.encoder = nn.Sequential(
            nn.Conv1d(input_features, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Decoder: tries to rebuild the original data
        self.decoder = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv1d(16, input_features, kernel_size=3, padding=1)
        )

    def forward(self, x):
        x = x.transpose(1, 2)

        encoded = self.encoder(x)
        decoded = self.decoder(encoded)

        return decoded.transpose(1, 2)


if __name__ == "__main__":

    model = ForexAutoencoder()

    sample = torch.randn(4, 24, 3)

    output = model(sample)

    print("Forex Autoencoder created successfully!")
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)

    print("Total model parameters:",
          sum(p.numel() for p in model.parameters()))