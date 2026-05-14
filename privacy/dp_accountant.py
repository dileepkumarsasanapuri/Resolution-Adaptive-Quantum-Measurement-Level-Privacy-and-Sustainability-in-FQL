class DPAccountant:
    """
    Tracks privacy budget across
    federated rounds and clients.
    """

    def __init__(self):
        self.client_eps = {}
        self.global_eps = 0.0

    def update_client(self, client_id, epsilon):
        if client_id not in self.client_eps:
            self.client_eps[client_id] = 0.0
        self.client_eps[client_id] += epsilon

    def update_global(self, epsilon):
        self.global_eps += epsilon

    def get_client_eps(self, client_id):
        return self.client_eps.get(client_id, 0.0)

    def summary(self):
        return {
            "global_epsilon": self.global_eps,
            "per_client_epsilon": self.client_eps
        }
