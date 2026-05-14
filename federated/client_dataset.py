class ClientDataset:
    def __init__(self,client_id,X,y,sensitive=True):
        self.client_id=client_id
        self.X=X
        self.y=y
        self.sensitive=sensitive
        
    def __len__(self):
        return len(self.X)
