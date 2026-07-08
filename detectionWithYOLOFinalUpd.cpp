#include <iostream>
#include <thread>
#include <mutex>
#include <chrono>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

bool running = true;
mutex capMutex;
Mat latestFrame;
const string rtspUrl = "rtsp://127.0.0.1:8554/live/cam";

void CaptureThread() {
    VideoCapture cap;
    cout << "[Capture] Thread started. Connecting to OBS RTSP stream..." << endl;
    
    while (running) {
        if (!cap.isOpened()) {
            setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;udp|fflags;nobuffer|flags;low_delay", 1);
            if (!cap.open(rtspUrl, CAP_FFMPEG)) { 
                cout << "[Capture ERROR] Cannot connect to OBS stream. Retrying..." << endl;
                this_thread::sleep_for(chrono::milliseconds(1000));
                continue; 
            }
            cout << "[Capture SUCCESS] Connected to OBS RTSP Stream!" << endl;
            cap.set(CAP_PROP_BUFFERSIZE, 1); 
        }
        
        Mat f;
        if (!cap.read(f)) { 
            cout << "[Capture ERROR] Stream active, but dropped a frame canvas." << endl;
            cap.release(); 
            continue; 
        }
        
        if (!f.empty()) {
            int exactPanelWidth = f.cols / 3; 
            Rect leftFaceRoi(0, 0, exactPanelWidth, f.rows);
            f = f(leftFaceRoi).clone(); 
        }
        
        lock_guard<mutex> lk(capMutex);
        swap(latestFrame, f); 
    }
}

int main() {
    thread t(CaptureThread);

    destroyAllWindows();
    const string windowName = "Threaded Webcam YOLOv8 Face Tracking";
    namedWindow(windowName, WINDOW_AUTOSIZE);

    cout << "[UI] Main window instantiated. Starting processing loop..." << endl;

    while (running) {
        Mat localFrame;
        {
            lock_guard<mutex> lk(capMutex);
            if (!latestFrame.empty()) {
                localFrame = latestFrame.clone();
            }
        }

        if (!localFrame.empty()) {
            imshow(windowName, localFrame);
        }

        char key = (char)waitKey(1);
        if (key == 'q' || key == 27) {
            running = false;
        }
    }

    cout << "[System] Shutting down execution engines safely..." << endl;
    if (t.joinable()) {
        t.join();
    }
    destroyAllWindows();
    return 0;
}