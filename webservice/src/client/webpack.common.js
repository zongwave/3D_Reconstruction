const path = require('path');
const CopyWebpackPlugin = require('copy-webpack-plugin');

module.exports = {
    entry: './src/client/render.ts',
    module: {
        rules: [
            {
                test: /\.tsx?$/,
                use: 'ts-loader',
                exclude: /node_modules/,
            },
        ],
    },
    resolve: {
        alias: {
            three: path.resolve('./node_modules/three')
        },
        extensions: ['.tsx', '.ts', '.js'],
    },
    output: {
        filename: 'bundle.js',
        path: path.resolve(__dirname, '../../dist/client'),
    },
    plugins: [
        new CopyWebpackPlugin({
            patterns: [
                { from: path.resolve(__dirname, 'index.html'), to: '../../dist/client/index.html' },
                { from: path.resolve(__dirname, 'favicon.ico'), to: '../../dist/client/favicon.ico' },
                { from: path.resolve(__dirname, 'preprocess_progress.gif'), to: '../../dist/client/preprocess_progress.gif' },
                { from: path.resolve(__dirname, 'train_3dgs_progress.gif'), to: '../../dist/client/train_3dgs_progress.gif' },
                { from: path.resolve(__dirname, 'mesh_progress.gif'), to: '../../dist/client/mesh_progress.gif' }
            ]
        })
    ]
};