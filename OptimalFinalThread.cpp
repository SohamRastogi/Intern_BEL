#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <numeric>
#include <thread>
#include <mutex>

using namespace std;
using namespace cv;

mutex frameMutex;
Mat sharedFrame;
bool isRunning = true;

void captureThreadFunc(string url) {
    VideoCapture cap(url, CAP_FFMPEG);
    cap.set(CAP_PROP_BUFFERSIZE, 1);
    cap.set(CAP_PROP_OPEN_TIMEOUT_MSEC, 3000);
    cap.set(CAP_PROP_READ_TIMEOUT_MSEC, 3000);

    Mat tempFrame;
    while (isRunning) {
        if (!cap.read(tempFrame)) {
            this_thread::sleep_for(chrono::milliseconds(10));
            continue;
        }
        frameMutex.lock();
        tempFrame.copyTo(sharedFrame);
        frameMutex.unlock();
    }
    cap.release();
}

class DistanceSmoother {
private:
    vector<double> history;
    size_t maxSize;
public:
    DistanceSmoother(size_t size = 10) : maxSize(size) {}
    double addAndSmooth(double val) {
        history.push_back(val);
        if (history.size() > maxSize) history.erase(history.begin());
        double sum = accumulate(history.begin(), history.end(), 0.0);
        return sum / history.size();
    }
};

int main() {
    string rtspUrl = "rtsp://192.168.144.25:8554/main.264";
    thread capThread(captureThreadFunc, rtspUrl);

    CascadeClassifier faceCascade;
    if (!faceCascade.load("/opt/homebrew/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")) {
        if (!faceCascade.load("haarcascade_frontalface_default.xml")) {
            cout << "Error: Could not load Cascade!" << endl;
            isRunning = false;
            capThread.join();
            return -1;
        }
    }
    const double KNOWN_FACE_WIDTH = 15.0;    
    const double FOCAL_LENGTH_FACTOR = 950.0; 
    DistanceSmoother smoother(12); 
    Mat localFrame, gray;

    cout << "Multi-Threaded Real-Time Drone Pipeline Active!" << endl;

    while (true) {
        frameMutex.lock();
        if (!sharedFrame.empty()) {
            sharedFrame.copyTo(localFrame);
        }
        frameMutex.unlock();

        if (localFrame.empty()) {
            this_thread::sleep_for(chrono::milliseconds(5));
            continue;
        }

        cvtColor(localFrame, gray, COLOR_BGR2GRAY);
        equalizeHist(gray, gray);

        vector<Rect> faces;
        faceCascade.detectMultiScale(gray, faces, 1.15, 4, CASCADE_SCALE_IMAGE, Size(40, 40));

        for (size_t i = 0; i < faces.size(); i++) {
            rectangle(localFrame, faces[i], Scalar(0, 255, 0), 2);
            int pixelWidth = faces[i].width;
            double rawDistanceCm = (KNOWN_FACE_WIDTH * FOCAL_LENGTH_FACTOR) / pixelWidth;
            double distanceMeters = smoother.addAndSmooth(rawDistanceCm) / 100.0;

            string distanceText = format("Dist: %.2f m", distanceMeters);
            putText(localFrame, distanceText, Point(faces[i].x, faces[i].y - 10),
                    FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);
        }

        imshow("Drone Live Face Tracking & Distance", localFrame);

        if (waitKey(1) == 27) break; 
    }

    isRunning = false;
    capThread.join();
    destroyAllWindows();
    return 0;
}