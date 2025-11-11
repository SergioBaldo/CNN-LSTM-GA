class Wrapper:
    """
    Wrapper class to execute genetic search algorithm.

    Attributes:
        sm (GeneticSearch): Instance of GeneticSearch.
        df_train (DataFrame): Training data.
        df_test (DataFrame): Test data.
        cwd (str): Current working directory.
    """

    def __init__(self, sm, df_train, df_test, cwd):
        """
        Initializes the Wrapper class.

        Args:
            sm (GeneticSearch): Instance of GeneticSearch.
            df_train (DataFrame): Training data.
            df_test (DataFrame): Test data.
            cwd (str): Current working directory.
        """
        self.sm = sm
        self.df_train = df_train
        self.df_test = df_test
        self.cwd = cwd

    def select(self):
        """
        Executes the search method of the GeneticSearch instance.

        Returns:
            None
        """
        self.sm.search(self.df_train, self.df_test, self.cwd)