<?php
if ($_SERVER['REQUEST_METHOD'] == 'POST') {
    $target_dir = "uploads/";
    $target_file = $target_dir . basename($_FILES["image"]["name"]);
    move_uploaded_file($_FILES["image"]["tmp_name"], $target_file);

    // Call Python script and pass image path
    $command = escapeshellcmd("python3 show_image.py " . $target_file);
    $output = shell_exec($command);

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
        <p><strong>Predicted Digit:</strong> $output</p>
        <a class='btn btn-secondary' href='index.php'>Try Another Image</a>
        <img src='$target_file' class='img-fluid mt-3' style='width:200px;'>
    </div>
    </body>
    </html>";
}
?>
