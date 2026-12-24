import numpy as np
from scipy.optimize import linear_sum_assignment


class HungarianAssociation:

    def associate(self, tracks, detections, max_distance=100.0):
        """
        Match existing tracks with new detections
        using the Hungarian Algorithm.
        """

        if len(tracks) == 0 or len(detections) == 0:
            return [], list(range(len(tracks))), list(range(len(detections)))

        cost_matrix = np.zeros((len(tracks), len(detections)))

        for i, track in enumerate(tracks):
            for j, detection in enumerate(detections):

                track_position = np.array(
                    track["position_xy_m"], dtype=float
                )

                detection_position = np.array(
                    detection["position_xy_m"], dtype=float
                )

                distance = np.linalg.norm(
                    track_position - detection_position
                )

                cost_matrix[i, j] = distance

        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        matches = []
        unmatched_tracks = list(range(len(tracks)))
        unmatched_detections = list(range(len(detections)))

        for row, col in zip(row_indices, col_indices):

            if cost_matrix[row, col] <= max_distance:

                matches.append((row, col))

                unmatched_tracks.remove(row)
                unmatched_detections.remove(col)

        return matches, unmatched_tracks, unmatched_detections