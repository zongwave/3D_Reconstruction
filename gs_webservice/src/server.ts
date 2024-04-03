import express from 'express';
import multer from 'multer';
import path from 'path';
import fs from 'fs';
const { execSync } = require('child_process');
import { existsSync, mkdirSync } from 'fs';

import { promisify } from 'util';
const readdir = promisify(fs.readdir);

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
            const extractPath = path.join('uploads', req.file.filename.replace('.zip', ''), 'images');
            console.log('extraction path:', extractPath);
            // Check if the extraction path exists, create it if it doesn't
            if (!existsSync(extractPath)) {
                mkdirSync(extractPath, { recursive: true });
            }
            try {
                // Construct the command to unzip the file
                const zipFile = path.join('uploads', req.file.filename);
                const command = `unzip -j -o "${zipFile}" -d "${extractPath}"`;
                console.log("zip file:", zipFile);
                console.log("extractiong path:", extractPath);
                // Execute the command synchronously
                execSync(command);
              
                // At this point, the extraction is complete, and you can proceed
                console.log('Extraction complete');
                // Get list of extracted images
                const extractedImages = fs.readdirSync(extractPath);

                // Send response with list of extracted images
                res.json({ extractedImages });
              } catch (error) {
                console.error('Error extracting zip file:', error);
                res.status(500).send('Error extracting zip file.');
              }
        } else {
            res.json({ filePath: uploadedFilePath });
        }
    } else {
        return res.status(400).send('No file was uploaded.');
    }
});


// Endpoint to get list of uploaded scene files
app.get('/sceneList', (req, res) => {
    const fs = require('fs');
    const path = require('path');
    fs.readdir('uploads/', (err: NodeJS.ErrnoException | null, files: string[]) => {
        if (err) {
            res.status(500).send('Unable to scan directory.');
            return;
        }

        let sceneSets = new Set(); // Use a Set to store unique scene ID

        files.forEach(file => {
            // Check if the item is a file
            if (fs.statSync(path.join('uploads/', file)).isFile()) {
                // Remove the file extension and add the scene to the Set
                const scene = file.substring(0, file.lastIndexOf('.')) || file;
                sceneSets.add(scene);
            }
        });

        // Convert the Set to an Array and send it as JSON
        res.json([...sceneSets]);
    });
});


app.get('/get-media-info/:scenename', async (req, res) => {
    const scenename = req.params.scenename;
    const uploadsDir = path.join(__dirname, '..', 'uploads');
    let mediaInfo: {
        video: string | null;
        images: string[];
    } = { video: null, images: [] };

    try {
        const filesAndDirs = await readdir(uploadsDir);

        // Check for a video file matching the scenename
        var videoExtensions = ['.mp4', '.avi', '.mkv', '.mov', '.wmv'];
        const videoFile = filesAndDirs.find(file => file.startsWith(scenename) && file.endsWith('.mp4'));
        if (videoFile) {
            mediaInfo.video = path.join('uploads', videoFile);
        }

        // Check if there's a directory matching the scenename and list images if it exists
        if (filesAndDirs.includes(scenename)) {
            const imagesDir = path.join(uploadsDir, scenename, 'images');
            const imageFiles = await readdir(imagesDir);
            mediaInfo.images = imageFiles.filter(file => /\.(jpg|jpeg|png)$/i.test(file))
                                         .map(image => path.join('uploads', scenename, 'images', image));
        }
        res.json(mediaInfo);
    } catch (error) {
        console.error('Failed to fetch media info:', error);
        res.status(500).send('Internal Server Error');
    }
});

// Custom route to invoke preprocess script
app.get('/run-preprocessing', (req, res) => {

    const { scenename, max_frames } = req.query;
    const filename = String(scenename) + '.mp4'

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
