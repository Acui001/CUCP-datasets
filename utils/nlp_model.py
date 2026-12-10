import torch

class Bert_SentimentClassifier(torch.nn.Module):
    def __init__(self, bert_model):
        super(Bert_SentimentClassifier, self).__init__()
        self.bert = bert_model
        self.dropout = torch.nn.Dropout(0.1)
        self.fc = torch.nn.Linear(768, 2)  # 输出维度为2，分别代表情绪的正负向

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.fc(pooled_output)
        return logits


class Bert_SensoryClassifier(torch.nn.Module):
    def __init__(self, bert_model):
        super(Bert_SensoryClassifier, self).__init__()
        self.bert = bert_model
        self.dropout = torch.nn.Dropout(0.1)
        self.fc = torch.nn.Linear(768, 6)  # 输出维度为2，分别代表情绪的正负向

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.fc(pooled_output)
        return logits

class Electra_SentimentClassifier(torch.nn.Module):
    def __init__(self, electra_model):
        super(Electra_SentimentClassifier, self).__init__()
        self.electra = electra_model.electra
        self.dropout = torch.nn.Dropout(0.1)
        self.fc = torch.nn.Linear(768, 2)  # Adjusted output dimension to 2 for binary classification

    def forward(self, input_ids, attention_mask, token_type_ids=None):  # Update forward method
        outputs = self.electra(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        logits = self.fc(pooled_output)
        return logits

class Electra_SensoryClassifier(torch.nn.Module):
    def __init__(self, electra_model):
        super(Electra_SensoryClassifier, self).__init__()
        self.electra = electra_model.electra
        self.dropout = torch.nn.Dropout(0.1)
        self.fc = torch.nn.Linear(768, 6)  # Adjusted output dimension to 2 for binary classification

    def forward(self, input_ids, attention_mask, token_type_ids=None):  # Update forward method
        outputs = self.electra(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        logits = self.fc(pooled_output)
        return logits

class Roberta_SentimentClassifier(torch.nn.Module):
    def __init__(self, bert_model):
        super(Roberta_SentimentClassifier, self).__init__()
        self.bert = bert_model
        self.dropout = torch.nn.Dropout(0.1)
        self.fc = torch.nn.Linear(768, 2)  # 输出维度为2，分别代表情绪的正负向

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.fc(pooled_output)
        return logits

class Roberta_SensoryClassifier(torch.nn.Module):
    def __init__(self, bert_model):
        super(Roberta_SensoryClassifier, self).__init__()
        self.bert = bert_model
        self.dropout = torch.nn.Dropout(0.1)
        self.fc = torch.nn.Linear(768, 6)  # 输出维度为2，分别代表情绪的正负向

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.fc(pooled_output)
        return logits

class XLnet_SentimentClassifier(torch.nn.Module):
    def __init__(self, xlnet_model):
        super(XLnet_SentimentClassifier, self).__init__()
        self.xlnet = xlnet_model
        self.dropout = torch.nn.Dropout(0.1)
        self.fc = torch.nn.Linear(768, 2)  # 输出维度为2，分别代表情绪的正负向

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.xlnet(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.last_hidden_state[:, -1, :]  # 使用最后一个token的hidden state
        pooled_output = self.dropout(pooled_output)
        logits = self.fc(pooled_output)
        return logits

class XLnet_SensoryClassifier(torch.nn.Module):
    def __init__(self, xlnet_model):
        super(XLnet_SensoryClassifier, self).__init__()
        self.xlnet = xlnet_model
        self.dropout = torch.nn.Dropout(0.1)
        self.fc = torch.nn.Linear(768, 6)  # 输出维度为2，分别代表情绪的正负向

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.xlnet(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.last_hidden_state[:, -1, :]  # 使用最后一个token的hidden state
        pooled_output = self.dropout(pooled_output)
        logits = self.fc(pooled_output)
        return logits