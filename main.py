import torch
from torch.utils.data import DataLoader
from kanstgnn.model import KAN_STGNN
from kanstgnn.utils import TrafficDataset

def train():
    dataset = TrafficDataset('dataset/traffic_data.csv')
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = KAN_STGNN(in_feats=3, hidden_dim=32, out_feats=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()

    for epoch in range(2):  # demo training
        for X, Y in loader:
            X = X.unsqueeze(2)  # add node dim
            L = torch.eye(X.shape[2])  # identity Laplacian
            preds = model(X, L).squeeze()
            loss = criterion(preds, Y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f'Epoch {epoch+1}, Loss: {loss.item()}')

if __name__ == "__main__":
    train()
