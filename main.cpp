// #include <opencv2/opencv.hpp>
// #include <iostream>
// #include <vector>
// #include <numeric>
// #include <chrono>

// using namespace cv;
// using namespace std;

// class DistanceSmoother
// {
// private:
//     vector<double> history;
//     size_t maxSize;

// public:
//     DistanceSmoother(size_t size = 10)
//         : maxSize(size)
//     {
//     }

//     double add(double value)
//     {
//         history.push_back(value);

//         if(history.size() > maxSize)
//             history.erase(history.begin());

//         double sum = accumulate(history.begin(),
//                                 history.end(),
//                                 0.0);

//         return sum / history.size();
//     }
// };

// int main()
// {

//     TickMeter processingTimer;
//     //---------------------------------------
//     // RTSP URL
//     //---------------------------------------

//     string rtspUrl =
//         "rtsp://192.168.144.25:8554/main.264";

//     VideoCapture cap(rtspUrl, CAP_FFMPEG);

//     if(!cap.isOpened())
//     {
//         cout<<"Unable to open RTSP stream"<<endl;
//         return -1;
//     }

//     cout<<"RTSP connected"<<endl;

//     cap.set(CAP_PROP_BUFFERSIZE, 1);
// cap.set(CAP_PROP_OPEN_TIMEOUT_MSEC, 3000);
// cap.set(CAP_PROP_READ_TIMEOUT_MSEC, 3000);

//     //---------------------------------------
//     // Keep latency low
//     //---------------------------------------

//     // cap.set(CAP_PROP_BUFFERSIZE,1);

//     //---------------------------------------
//     // Face detector
//     //---------------------------------------

//     CascadeClassifier faceCascade;

//     if(!faceCascade.load("../../data/haarcascade_frontalface_default.xml"))
//     {
//         cout<<"Cannot load Haar Cascade"<<endl;
//         return -1;
//     }

//     //---------------------------------------
//     // Camera parameters
//     //---------------------------------------

//     const double FACE_WIDTH_CM = 15.0;
//     const double FOCAL_LENGTH = 950.0;

//     //---------------------------------------

//     DistanceSmoother smoother(10);

//     Mat frame;
//     Mat smallFrame;
//     Mat gray;

//     // TickMeter fpsTimer;

//     int processedFrames=0;

//     double fps=0.0;

//     cout<<"System Ready"<<endl;

//         int frameCounter = 0;

//     while (true)
//     {
//         // fpsTimer.start();
//         // processingTimer.start();

//         // Drop one buffered frame to reduce latency
//         if (!cap.read(frame))
// {
//     cout << "Frame read failed. Reconnecting..." << endl;

//     cap.release();

//     while (!cap.open(rtspUrl, CAP_FFMPEG))
//     {
//         cout << "Reconnect failed. Retrying..." << endl;
//         waitKey(1000);
//     }

//     cout << "Reconnected." << endl;
//     continue;
// }
    

//         if (frame.empty())
//             continue;

//         // imshow("Robust Face Tracking & Distance", frame);

// // char key = (char)waitKey(1);

// // if(key == 27 || key == 'q')
// //     break;

//         frameCounter++;

// const int SKIP = 2;      // Process every 2nd frame

// // frameCounter++;

// if(frameCounter % SKIP != 0)
// {
//     continue;
// }

// processingTimer.start();


//         //--------------------------------------------------
//         // Resize for faster detection
//         //--------------------------------------------------

//         resize(frame,
//        smallFrame,
//        Size(),
//        0.35,
//        0.35,
//        INTER_LINEAR);

//         cvtColor(smallFrame, gray, COLOR_BGR2GRAY);
            
//         // equalizeHist(gray, gray);

//         //--------------------------------------------------
//         // Face Detection
//         //--------------------------------------------------

//         vector<Rect> faces;

//       faceCascade.detectMultiScale(
//     gray,
//     faces,
//     1.30,
//     5,
//     CASCADE_SCALE_IMAGE,
//     Size(80,80));

//         //--------------------------------------------------
//         // Draw detections
//         //--------------------------------------------------

//         for (const Rect& r : faces)
//         {
//             Rect face(
//                 r.x * 2,
//                 r.y * 2,
//                 r.width * 2,
//                 r.height * 2);

//             rectangle(frame,
//                       face,
//                       Scalar(0,255,0),
//                       2);

//             // double distanceCm =
//             //     (FACE_WIDTH_CM * FOCAL_LENGTH) /
//             //     face.width;

//             // distanceCm = smoother.add(distanceCm);

//             // string txt =
//             //     format("%.2f m", distanceCm/100.0);

//             // putText(frame,
//             //         txt,
//             //         Point(face.x,
//             //               face.y-10),
//             //         FONT_HERSHEY_SIMPLEX,
//             //         0.7,
//             //         Scalar(0,255,0),
//             //         2);
//         }

//         //--------------------------------------------------
//         // FPS
//         //--------------------------------------------------

//        processingTimer.stop();

// double timeMs = processingTimer.getTimeMilli();

// processingTimer.reset();

//         if(timeMs > 0)
//             fps = 1000.0 / timeMs;

//         // putText(frame,
//         //         format("FPS : %.1f",fps),
//         //         Point(20,35),
//         //         FONT_HERSHEY_SIMPLEX,
//         //         0.8,
//         //         Scalar(0,255,255),
//         //         2);

//         imshow("Robust Face Tracking & Distance", frame);

//         char key = (char)waitKey(1);

//         if(key==27 || key=='q')
//             break;
//     }

//     cap.release();

//     destroyAllWindows();

//     return 0;
// }



#include <opencv2/opencv.hpp>
#include <iostream>

int main()
{
    std::string rtsp =
        "rtsp://192.168.144.25:8554/main.264";

    cv::VideoCapture cap(rtsp);

    if (!cap.isOpened())
    {
        std::cout << "Failed to open RTSP stream" << std::endl;
        return -1;
    }

    cv::Mat frame;

    while (true)
    {
        if (!cap.read(frame))
        {
            std::cout << "Frame not received" << std::endl;
            break;
        }

        cv::imshow("RTSP", frame);

        if (cv::waitKey(1) == 27)   // ESC
            break;
    }

    cap.release();
    cv::destroyAllWindows();

    return 0;
}   