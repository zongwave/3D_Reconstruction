import express from 'express';
import multer from 'multer';
import path from 'path';
import fs from 'fs';

import * as unzipper from 'unzipper';

const app = express();

const storage = multer.diskStorage({
  destination: 'uploads/',
  filename: function (req, file, cb) {
    cb(null, file.originalname);
  }
});

const upload = multer({ storage: storage });

// Serve static files from the "public" directory
app.use(express.static(path.join(__dirname, 'public')));

// Serve uploaded files from the "uploads" directory directly
app.use('/uploads', express.static(path.join(__dirname, '..', 'uploads')));

app.post('/upload', upload.single('file'), (req, res) => {
    if (req.file && req.file.filename) {
        const uploadedFilePath = `uploads/${req.file.filename}`;

        console.log('upload file:', uploadedFilePath);
        console.log('file mimetype:', req.file.mimetype);

        if (req.file.mimetype === 'application/zip' || req.file.mimetype === 'application/x-zip-compressed') {
            // Extract zip file
            fs.createReadStream(uploadedFilePath)
                .pipe(unzipper.Extract({ path: 'uploads/' + req.file.filename.replace('.zip', '') }))
                .on('finish', () => {
                // Remove the original zip file
                fs.unlinkSync(uploadedFilePath);

                // Get list of extracted images
                const extractedImages = fs.readdirSync('uploads/' + req.file!.filename.replace('.zip', ''));
                
                // Send response with list of extracted images
                res.json({ extractedImages });
            })
            .on('error', (error: NodeJS.ErrnoException) => {
                console.error('Error extracting zip file:', error);
                res.status(500).send('Error extracting zip file.');
            });
        } else {
            res.json({ filePath: uploadedFilePath });
        }
    } else {
        return res.status(400).send('No file was uploaded.');
    }
});

// Endpoint to get list of uploaded files
app.get('/fileList', (req, res) => {
    fs.readdir('uploads/', (err: NodeJS.ErrnoException | null, files: string[]) => {
        if (err) {
            res.status(500).send('Unable to scan directory.');
        }

        res.json(files);
    });
});

// Custom route to serve video files
app.get('/uploads/:filename', (req, res) => {
    const filename = req.params.filename;
    const videoPath = path.join(__dirname, 'uploads', filename);

    console.log('Attempting to locate video file at:', videoPath);

    // Check if the file exists
    fs.access(videoPath, fs.constants.F_OK, (err) => {
        if (err) {
            res.status(404).send('File not found.');
            return;
        }
        
        // Stream the file to the response
        const fileStream = fs.createReadStream(videoPath);
        fileStream.pipe(res);
    });
});

// Custom route to invoke preprocess script
app.get('/preprocess-video', (req, res) => {

    const { filename, max_frames } = req.query;

    // Assuming the shell script is located in the scripts folder
    const scriptPath = path.join(__dirname, 'scripts', 'pre_process.sh');

    // Assuming you are using child_process to execute the shell script
    const { spawn } = require('child_process');
    console.log(`preprocess video script:${scriptPath}, filename:${filename}`);
    const shell = spawn('sh', [scriptPath, filename, max_frames]);

    shell.stdout.on('data', (data: any) => {
        console.log(`Preprocess video output: ${data}`);
    });

    shell.stderr.on('data', (data: any) => {
        const message = data.toString();
        if (message.toLowerCase().includes('error')) {
            console.error(`Preprocess video error: ${message}`);
        } else {
            console.log(`Preprocess video message: ${message}`);
        }
    });

    shell.on('close', (code: any) => {
        console.log(`Preprocess video exited with code ${code}`);
        if (code === 0) {
            res.status(200).send('Preprocess video executed successfully.');
        } else {
            res.status(500).send('Error preprocess video.');
        }
    });
});


// Endpoint to run the shell script
app.get('/run-trainning', (req, res) => {

    const { scenename } = req.query;
    const defaultModelPath = '/gsplt/gaussian-splatting'; // Replace this with the actual absolute path to your model1 directory
    const modelPathArgIndex = process.argv.indexOf('--modelPath');
    const modelPath = modelPathArgIndex !== -1 ? process.argv[modelPathArgIndex + 1] : defaultModelPath;

    // Construct the full path to the train.py script
    const train_script = path.join(modelPath, 'train.py');

    const scriptPath = path.join(__dirname, 'scripts', 'run_train.sh');

    // Assuming you are using child_process to execute the shell script
    const { spawn } = require('child_process');

    console.log(`run trainning script:${scriptPath}, filename:${scenename}`);

    // Execute the shell script with the modified modelPath
    const shell = spawn('sh', [scriptPath, train_script, scenename]);

    shell.stdout.on('data', (data: any) => {
        console.log(`Run trainning output: ${data}`);
    });

    shell.stderr.on('data', (data: any) => {
        const message = data.toString();
        if (message.toLowerCase().includes('error')) {
            console.error(`Run trainning error: ${message}`);
        } else {
            console.log(`Run trainning successfully: ${message}`);
        }
    });

    shell.on('close', (code: any) => {
        console.log(`Run trainning exited with code ${code}`);
        if (code === 0) {
            res.status(200).send('Run trainning successfully.');
        } else {
            res.status(500).send('Error executing run trainning.');
        }
    });
    
  });
  

// Start the server
const PORT = 3000;
app.listen(PORT, () => {
    console.log('Server is running on port 3000.');
});
