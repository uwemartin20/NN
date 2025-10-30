<?php
if ($_FILES['image']['error'] == UPLOAD_ERR_OK) {
    $uploadDir = __DIR__ . '/uploads/';
    if (!file_exists($uploadDir)) {
        mkdir($uploadDir, 0777, true);
    }
    $filename = basename($_FILES['image']['name']);
    $filePath = $uploadDir . $filename;
    move_uploaded_file($_FILES['image']['tmp_name'], $filePath);

    // Send image to Python API
    $apiUrl = 'http://python:5000/predict';
    $curl = curl_init();
    $cfile = new CURLFile($filePath, 'image/png', $filename);
    curl_setopt_array($curl, [
        CURLOPT_URL => $apiUrl,
        CURLOPT_POST => true,
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_POSTFIELDS => ['image' => $cfile]
    ]);
    $response = curl_exec($curl);
    curl_close($curl);

    $result = json_decode($response, true);
    echo "<!DOCTYPE html>
    <html lang='en'>
    <head>
        <meta charset='UTF-8'>
        <title>Prediction Result</title>
        <link rel='stylesheet' href='https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css'>
    </head>
    <body class='bg-light'>
    <div class='container mt-5'>
        <h2 class='mb-4'>Prediction Result</h2>
        <p><strong>Predicted Digit: </strong><h6>" . htmlspecialchars($result['prediction']) . "</h6></p>
        <a class='btn btn-secondary' href='index.php'>Try Another Image</a>
        <img src='uploads/$filename' class='img-fluid mt-3' style='width:200px;'>
    </div>
    </body>
    </html>";
} else {
    echo "Error uploading image.";
}
?>
