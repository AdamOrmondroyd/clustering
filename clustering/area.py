import numpy as np
from scipy.spatial import distance_matrix
from clustering.knn import distance2_knn
import flexknot
from tqdm import tqdm
print("asdfjkl")
from mpi4py import MPI
from time import sleep


def calculate_area(position_matrix, ii, prior, flexknot, x_min, x_max, y_min, y_max):
    cubeii = position_matrix[ii]
    thetaii = prior(cubeii)
    areas = np.zeros(len(position_matrix))
    for i, cubei in enumerate(position_matrix):
        thetai = prior(cubei)
        areas[i] = flexknot.area(thetai, thetaii)
        areas[i] /= ((x_max - x_min) * (y_max - y_min))
    return areas


class AreaMetric:
    def __init__(self, x_min, x_max, y_min, y_max,
                 adaptive=False, N_min=None, N_max=None):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        if adaptive:
            if N_min is None or N_max is None:
                raise ValueError("Must provide N_min and N_max for adaptive case")
            self.flexknot = flexknot.AdaptiveKnot(x_min, x_max)
            self.prior = flexknot.AdaptiveKnotPrior(x_min, x_max, y_min, y_max, N_min, N_max)
        else:
            self.flexknot = flexknot.FlexKnot(x_min, x_max)
            self.prior = flexknot.FlexKnotPrior(x_min, x_max, y_min, y_max)

    def __call__(self, position_matrix):
        print("Area clustering", flush=True)
        # initialize MPI and get the rank and size
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        print(rank)

        # split the position matrix into chunks based on the number of processes
        chunk_size = len(position_matrix) // size
        start = rank * chunk_size
        end = (rank + 1) * chunk_size
        if rank == size - 1:
            end = len(position_matrix)
        chunk = position_matrix[start:end]

        # calculate the areas matrix for the current process
        local_areas = np.zeros((len(chunk), len(position_matrix)))
        for ii, cubeii in enumerate(tqdm(chunk)):
            thetaii = self.prior(cubeii)
            for i, cubei in enumerate(position_matrix):
                thetai = self.prior(cubei)
                local_areas[ii, i] = self.flexknot.area(thetai, thetaii)
                local_areas[ii, i] /= ((self.x_max - self.x_min) * (self.y_max - self.y_min))

        # gather the local areas matrices from all processes
        all_areas = comm.gather(local_areas, root=0)

        # concatenate the areas matrices and return the result on the root process
        if rank == 0:
            areas = np.concatenate(all_areas)
            return areas


class EulerMetric:
    def __init__(self):
        pass

    def __call__(self, position_matrix):
        return distance_matrix(position_matrix, position_matrix) ** 2


def calculate_distance(g, p, position_matrix):
    return g(position_matrix[:, p])


class Metric:
    def __init__(self, metrics, params):
        """
        metrics are callables which return squared distance matrix,
        and params list the indices used for each metric
        """
        if len(metrics) != len(params):
            raise ValueError("Need same number of metrics as parameter lists")
        self.metrics = metrics
        self.params = params

    def __call__(self, position_matrix):
        # distance2_matrix = np.zeros((len(position_matrix),
        #                              len(position_matrix)))
        # for g, p in zip(self.metrics, self.params):
        #     distance2_matrix += g(position_matrix[:, p])
        with Pool(2) as pool:
            results = pool.starmap(
                    calculate_distance,
                    [(g, p, position_matrix) for g, p in
                     zip(self.metrics, self.params)])
        return np.sum(results)


class MetricCluster:
    """
    This can be used to combine AreaDistance with standard distance2 KNN.
    """

    def __init__(self, metric):
        """
        metric: Callable. Takes a position matrix and
        returns squared distance matrix
        """
        self.metric = metric

    def __call__(self, position_matrix):
        return distance2_knn(self.metric(position_matrix))
