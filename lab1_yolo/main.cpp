#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <chrono>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: yolo_video model.onnx in.mp4 out.mp4 [cpu|cuda]\n"; return 1; }
    const int S = 640;
    const float confThr = 0.25f, iouThr = 0.45f;

    cv::dnn::Net net = cv::dnn::readNetFromONNX(argv[1]);
    if (argc > 4 && std::string(argv[4]) == "cuda") {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA_FP16);
    }

    cv::VideoCapture cap(argv[2]);
    cv::VideoWriter writer;
    cv::Mat frame;
    int n = 0;
    double ms = 0;
    while (cap.read(frame)) {
        auto t0 = std::chrono::steady_clock::now();

        float r = std::min(S / (float)frame.rows, S / (float)frame.cols);
        int nw = std::round(frame.cols * r), nh = std::round(frame.rows * r);
        int left = (S - nw) / 2, top = (S - nh) / 2;
        cv::Mat img(S, S, CV_8UC3, cv::Scalar(114, 114, 114)), resized;
        cv::resize(frame, resized, cv::Size(nw, nh));
        resized.copyTo(img(cv::Rect(left, top, nw, nh)));

        net.setInput(cv::dnn::blobFromImage(img, 1.0 / 255, cv::Size(), cv::Scalar(), true, false));
        cv::Mat out = net.forward();
        const int A = out.size[1], N = out.size[2];
        cv::Mat pred(A, N, CV_32F, out.ptr<float>());

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> classes;
        for (int j = 0; j < N; ++j) {
            cv::Point cls;
            double score;
            cv::minMaxLoc(pred(cv::Rect(j, 4, 1, A - 4)), nullptr, &score, nullptr, &cls);
            if (score < confThr) continue;
            float cx = pred.at<float>(0, j), cy = pred.at<float>(1, j);
            float w = pred.at<float>(2, j), h = pred.at<float>(3, j);
            boxes.emplace_back((cx - w / 2 - left) / r, (cy - h / 2 - top) / r, w / r, h / r);
            scores.push_back((float)score);
            classes.push_back(cls.y);
        }
        std::vector<int> keep;
        cv::dnn::NMSBoxesBatched(boxes, scores, classes, confThr, iouThr, keep);
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        for (int k : keep) {
            cv::rectangle(frame, boxes[k], cv::Scalar(0, 255, 0), 2);
            cv::putText(frame, std::to_string(classes[k]) + cv::format(" %.2f", scores[k]), boxes[k].tl(),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        }
        if (!writer.isOpened()) writer.open(argv[3], cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 30, frame.size());
        writer.write(frame);
        ++n;
    }
    std::cout << "Кадров: " << n << ", среднее время: " << ms / n << " мс/кадр\n";
    return 0;
}
