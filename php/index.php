<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Image Prediction</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body class="bg-light">
<div class="container mt-5">
    <h2 class="text-center mb-4">Upload Image for Prediction</h2>
    <form action="upload.php" method="POST" enctype="multipart/form-data" class="p-4 bg-white rounded shadow-sm">
        <div class="mb-3">
            <input type="file" name="image" class="form-control" required>
        </div>
        <button class="btn btn-primary w-100" type="submit">Predict</button>
    </form>
</div>
</body>
</html>
