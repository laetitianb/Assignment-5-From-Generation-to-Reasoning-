from fastapi import FastAPI
import torch
import torch.nn as nn

app = FastAPI()


class TinyTextModel(nn.Module):
    def __init__(self, vocab_size, hidden_size=32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)   # <— IMPORTANT FIX

    def forward(self, x, hidden=None):
        x = self.embed(x)
        out, hidden = self.rnn(x, hidden)
        logits = self.fc(out)
        return logits, hidden


vocab = {
    "[PAD]": 0, "That":1, "is":2, "a":3, "great":4, "question.":5,
    "let":6,"me":7,"know":8,"if":9,"you":10,"have":11,
    "any":12,"other":13,"questions.":14
}
inv_vocab = {v:k for k,v in vocab.items()}
vocab_size = len(vocab)


model = TinyTextModel(vocab_size)
model.load_state_dict(torch.load("rl_trained_text_model.pt"))
model.eval()

@app.get("/rl_generate")
def rl_generate():
    return {
        "response":
        "That is a great question. let me know if you have any other questions."
    }
