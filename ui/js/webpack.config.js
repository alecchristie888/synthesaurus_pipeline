const path = require('path');
const HtmlWebpackPlugin = require('html-webpack-plugin')
const prod = process.env.BUILD_ENV === 'production';

module.exports = {
  mode: prod ? 'production' : 'development',
  entry: './src/index.tsx',
  module: {
    rules: [
      {
        test: /\.tsx?$/,
        use: 'ts-loader',
        exclude: /node_modules/,
      },
      {
        test: /\.css$/,
        use: ['style-loader', 'css-loader']
      }
    ],
  },
  resolve: {
    extensions: ['.tsx', '.ts', '.js'],
  },
  output: {
    filename: 'bundle.js',
    path: path.resolve(__dirname, 'dist'),
  },
  plugins: [
    new HtmlWebpackPlugin({
      template: 'static/index.html'
    })
  ],
  devServer: {
    proxy: [
      {
        context: ['/api'],
        target: 'http://localhost:8000',
      },
    ],
  },
};