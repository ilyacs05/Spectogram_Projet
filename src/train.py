import numpy as np
import torch
from tqdm import tqdm

from src import config
from src.dataset import get_dataloaders
from src.model import SpecModel
from src.utils import multiclass_accuracy

def train_fn(model, dataloader, optimizer, current_epoch):

    model.train()
    total_loss = 0.0
    total_acc = 0.0
    progress_bar = tqdm(dataloader, desc = 'EPOCH' + '[TRAIN]' + str(current_epoch + 1) + '/' + str(config.EPOCHS))

    for t, data in enumerate(progress_bar) :
        images, labels = data
        images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)

        optimizer.zero_grad()
        logits, loss = model(images, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += multiclass_accuracy(logits, labels)

        temp = {'loss' : '%6f' %float(total_loss/(t+1)), 'accuracy' : '%6f' %float(total_acc/(t+1))}

        progress_bar.set_postfix(temp)

    return total_loss / len(dataloader), total_acc / len(dataloader)




def eval_fn(model, dataloader, current_epoch):

    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    progress_bar = tqdm(dataloader, desc = 'EPOCH' + '[VALID]' + str(current_epoch + 1) + '/' + str(config.EPOCHS))

    with torch.no_grad():
        for t, data in enumerate(progress_bar) :
            images, labels = data
            images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)

            logits, loss = model(images, labels)

            total_loss += loss.item()
            total_acc += multiclass_accuracy(logits, labels)

            temp = {'loss' : '%6f' %float(total_loss/(t+1)), 'accuracy' : '%6f' %float(total_acc/(t+1))}

            progress_bar.set_postfix(temp)

        return total_loss / len(dataloader), total_acc / len(dataloader)




def fit(model, trainloader, validloader, optimizer):

    config.MODEL_DIR.mkdir(exist_ok=True)
    best_valid_loss = np.inf

    for i in range(config.EPOCHS):
        train_loss, train_acc = train_fn(model, trainloader, optimizer, i)
        valid_loss, valid_acc = eval_fn(model, validloader, i)

        if valid_loss < best_valid_loss:
            torch.save(model.state_dict(), config.MODEL_DIR / (config.MODEL_NAME + '-best-weights.pt'))
            print('SAVED-BEST-WEIGHTS')
            best_valid_loss = valid_loss


if __name__ == "__main__":
    trainloader, validloader = get_dataloaders()
    model = SpecModel().to(config.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)
    fit(model, trainloader, validloader, optimizer)
