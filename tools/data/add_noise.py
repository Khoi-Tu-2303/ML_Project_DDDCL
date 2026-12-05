"""
Các hàm bơm nhiễu nhãn (label noise) vào dữ liệu bảng, dùng để kiểm tra độ vững của phương pháp.

Có ba kiểu nhiễu, khác nhau ở chỗ mẫu nào dễ bị lật nhãn:

| Hàm                              | Mẫu dễ bị lật                    | Nhãn mới                    |
|----------------------------------|----------------------------------|-----------------------------|
| `add_ncar_noise`                 | mọi mẫu như nhau                 | ngẫu nhiên trong lớp khác   |
| `add_nnar_geometric_truncated`   | mẫu nằm xa tâm lớp của nó        | lớp khác có tâm gần mẫu nhất|
| `add_nnar_decision_boundary`     | mẫu nằm sát biên quyết định SVM  | lớp khác có xác suất cao nhất|

NCAR (Noisy Completely At Random): việc lật nhãn không phụ thuộc vào đặc trưng hay nhãn.
NNAR (Noisy Not At Random): xác suất lật nhãn phụ thuộc vào vị trí của mẫu.

Cả ba hàm đều không sửa mảng đầu vào và trả về cùng một cặp `(y_noisy, noisy_indices)`.
`noise_rate` là tỷ lệ nhiễu theo kỳ vọng, nên số nhãn bị lật thực tế dao động quanh nó.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Trần xác suất lật của một mẫu trong nhiễu theo biên quyết định.
MAX_FLIP_PROB = 0.95


def _flip_to_random_other_class(y, indices, rng):
    """
    Đổi nhãn của các mẫu được chọn sang một lớp khác, chọn đều ngẫu nhiên.

    Tham số:
        y: mảng nhãn gốc, shape (n_samples,).
        indices: chỉ số các mẫu cần lật nhãn.
        rng: bộ sinh số ngẫu nhiên `numpy.random.Generator`.

    Trả về:
        Bản sao của `y` đã lật nhãn tại `indices`. Nhãn mới luôn khác nhãn gốc.
    """
    classes = np.unique(y)
    y_noisy = y.copy()
    for idx in indices:
        other_classes = classes[classes != y[idx]]
        y_noisy[idx] = rng.choice(other_classes)
    return y_noisy


def _compute_centroid_distances(X, y):
    """
    Tính khoảng cách Euclid từ mỗi mẫu tới tâm của từng lớp.

    Tham số:
        X: ma trận đặc trưng, shape (n_samples, n_features).
        y: mảng nhãn, shape (n_samples,).

    Trả về:
        classes: các nhãn lớp đã sắp xếp, shape (n_classes,).
        distances: shape (n_samples, n_classes); phần tử [i, k] là khoảng cách
            từ mẫu i tới tâm của lớp classes[k].
    """
    classes = np.unique(y)
    centroids = [X[y == c].mean(axis=0) for c in classes]
    distances = np.column_stack([np.linalg.norm(X - center, axis=1) for center in centroids])
    return classes, distances


def add_ncar_noise(y, noise_rate, random_state=42):
    """
    Thêm nhiễu NCAR (nhiễu nhãn đối xứng, đều trên mọi mẫu).

    Mỗi mẫu bị lật nhãn độc lập với xác suất `noise_rate`.
    Nhãn mới được chọn đều trong các lớp còn lại.

    Tham số:
        y: mảng nhãn, shape (n_samples,), có ít nhất 2 lớp.
        noise_rate: xác suất lật nhãn của mỗi mẫu, trong [0, 1].
        random_state: seed để kết quả lặp lại được.

    Trả về:
        y_noisy: bản sao của `y` đã thêm nhiễu.
        noisy_indices: chỉ số các mẫu bị lật nhãn.
    """
    rng = np.random.default_rng(random_state)

    # Bước 1: chọn mẫu bị nhiễu
    flip_mask = rng.random(len(y)) < noise_rate
    noisy_indices = np.where(flip_mask)[0]

    # Bước 2: lật nhãn các mẫu đã chọn
    y_noisy = _flip_to_random_other_class(y, noisy_indices, rng)
    return y_noisy, noisy_indices


def add_nnar_geometric_truncated(X, y, noise_rate=0.2, tail_fraction=0.4, random_state=42):
    """
    Thêm nhiễu NNAR cắt cụt: chỉ những mẫu ở rìa (xa tâm lớp) mới có thể bị lật nhãn.

    Các bước:
        1. Tính khoảng cách Euclid trên đặc trưng gốc (không chuẩn hóa) từ mỗi mẫu
           tới tâm của từng lớp.
        2. Vùng rìa gồm `tail_fraction` mẫu có khoảng cách tới tâm lớp của chính nó lớn nhất
           (ngưỡng tính chung trên toàn tập, không tính riêng từng lớp).
        3. Mỗi mẫu ở rìa bị lật với xác suất noise_rate / tail_fraction,
           nên tỷ lệ nhiễu kỳ vọng trên toàn tập xấp xỉ `noise_rate`.
        4. Nhãn mới là lớp khác có tâm gần mẫu đó nhất.

    Lưu ý: vì không chuẩn hóa, đặc trưng có thang đo lớn sẽ chi phối khoảng cách.

    Tham số:
        X: ma trận đặc trưng số, shape (n_samples, n_features).
        y: mảng nhãn, shape (n_samples,), có ít nhất 2 lớp.
        noise_rate: tỷ lệ nhiễu kỳ vọng trên toàn tập.
        tail_fraction: tỷ lệ mẫu thuộc vùng rìa, phải >= `noise_rate`.
        random_state: seed để kết quả lặp lại được.

    Trả về:
        y_noisy: bản sao của `y` đã thêm nhiễu.
        noisy_indices: chỉ số các mẫu bị lật nhãn.

    Lỗi:
        AssertionError nếu `tail_fraction < noise_rate`.
    """
    assert tail_fraction >= noise_rate, "tail_fraction phải >= noise_rate để đủ mẫu lật nhãn."
    rng = np.random.default_rng(random_state)
    n_samples = len(y)
    rows = np.arange(n_samples)

    # Bước 1: khoảng cách trên đặc trưng gốc
    classes, distances = _compute_centroid_distances(X, y)

    own_class = np.searchsorted(classes, y)  # vị trí của nhãn mỗi mẫu trong `classes`
    distance_to_own = distances[rows, own_class]

    # Bước 2: xác định vùng rìa
    threshold = np.quantile(distance_to_own, 1.0 - tail_fraction)
    in_tail = distance_to_own >= threshold

    # Bước 3: chọn mẫu bị nhiễu trong vùng rìa
    flip_prob = min(1.0, noise_rate / tail_fraction)
    flip_mask = in_tail & (rng.random(n_samples) < flip_prob)
    noisy_indices = np.where(flip_mask)[0]

    # Bước 4: lật sang lớp khác có tâm gần nhất
    distances_to_others = distances.copy()
    distances_to_others[rows, own_class] = np.inf  # loại lớp của chính mẫu
    nearest_other_class = classes[distances_to_others.argmin(axis=1)]

    y_noisy = y.copy()
    y_noisy[noisy_indices] = nearest_other_class[noisy_indices]
    return y_noisy, noisy_indices


def add_nnar_decision_boundary(X, y, noise_rate=0.2, sharpness=2.0, random_state=42):
    """
    Thêm nhiễu NNAR theo biên quyết định: mẫu càng sát biên của SVM càng dễ bị lật nhãn.

    Các bước:
        1. Chuẩn hóa đặc trưng (StandardScaler), rồi khớp SVM kernel RBF.
        2. Đo độ gần biên của mỗi mẫu:
           - 2 lớp: |decision_function|, càng gần 0 càng sát biên;
           - nhiều lớp: hiệu giữa điểm của lớp cao nhất và lớp cao nhì.
        3. Đổi thành điểm gần biên exp(-sharpness * khoảng cách), rồi co giãn thành
           xác suất lật sao cho tỷ lệ nhiễu kỳ vọng trên toàn tập bằng `noise_rate`.
        4. Nhãn mới là lớp khác nhãn gốc có xác suất dự đoán của SVM cao nhất.

    Lưu ý:
        - Scaler và SVM được khớp trên chính dữ liệu truyền vào. Chỉ truyền tập train,
          để thông tin của tập validation/test không ảnh hưởng tới nhiễu.
        - Giá trị của `decision_function` là điểm quyết định, không phải khoảng cách Euclid
          tới biên trong không gian đặc trưng.
        - Xác suất lật bị chặn trên bởi `MAX_FLIP_PROB` và phần bị chặn không được phân bổ lại,
          nên tỷ lệ nhiễu thực tế có thể thấp hơn `noise_rate`.

    Tham số:
        X: ma trận đặc trưng số, shape (n_samples, n_features).
        y: mảng nhãn, shape (n_samples,), có ít nhất 2 lớp.
        noise_rate: tỷ lệ nhiễu kỳ vọng trên toàn tập.
        sharpness: độ tập trung nhiễu vào biên; càng lớn nhiễu càng bám sát biên.
            Bằng 0 thì mọi mẫu có xác suất lật như nhau.
        random_state: seed cho cả SVM và việc chọn mẫu bị lật.

    Trả về:
        y_noisy: bản sao của `y` đã thêm nhiễu.
        noisy_indices: chỉ số các mẫu bị lật nhãn.
    """
    rng = np.random.default_rng(random_state)
    n_samples = len(y)
    rows = np.arange(n_samples)

    # Bước 1: chuẩn hóa rồi khớp SVM để xác định biên quyết định
    X_scaled = StandardScaler().fit_transform(X)
    svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=random_state)
    svm.fit(X_scaled, y)

    # Bước 2: khoảng cách tới biên
    scores = svm.decision_function(X_scaled)
    if len(svm.classes_) == 2:
        distance_to_boundary = np.abs(scores)
    else:
        sorted_scores = np.sort(scores, axis=1)
        distance_to_boundary = sorted_scores[:, -1] - sorted_scores[:, -2]

    # Bước 3: đổi khoảng cách thành xác suất lật
    proximity = np.exp(-sharpness * distance_to_boundary)
    flip_probs = proximity * (noise_rate * n_samples / np.sum(proximity))
    flip_probs = np.clip(flip_probs, 0.0, MAX_FLIP_PROB)

    flip_mask = rng.random(n_samples) < flip_probs
    noisy_indices = np.where(flip_mask)[0]

    # Bước 4: lật sang lớp khác có xác suất dự đoán cao nhất
    probs = svm.predict_proba(X_scaled)
    probs[rows, np.searchsorted(svm.classes_, y)] = -1.0  # loại lớp của chính mẫu

    y_noisy = y.copy()
    y_noisy[noisy_indices] = svm.classes_[probs[noisy_indices].argmax(axis=1)]
    return y_noisy, noisy_indices
