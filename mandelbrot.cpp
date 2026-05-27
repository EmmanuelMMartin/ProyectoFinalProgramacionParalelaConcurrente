#include <iostream>
#include <vector>
#include <complex>
#include <chrono>
#include <fstream>

using namespace std;
using namespace std::chrono;

// Configuración de Ultra-Alta Resolución (8K)
const int WIDTH = 7680;
const int HEIGHT = 4320;
const int MAX_ITER = 1000;

// Kernel de convolución (Desenfoque pesado 5x5)
const int KERNEL_SIZE = 5;
const double blurKernel[5][5] = {
    {1/273.0, 4/273.0,  7/273.0,  4/273.0,  1/273.0},
    {4/273.0, 16/273.0, 26/273.0, 16/273.0, 4/273.0},
    {7/273.0, 26/273.0, 41/273.0, 26/273.0, 7/273.0},
    {4/273.0, 16/273.0, 26/273.0, 16/273.0, 4/273.0},
    {1/273.0, 4/273.0,  7/273.0,  4/273.0,  1/273.0}
};

// Estructura para pixeles RGB
struct Pixel {
    unsigned char r, g, b;
};

// Tarea A: Generar el Conjunto de Mandelbrot
void generateMandelbrot(vector<Pixel>& image) {
    for (int y = 0; y < HEIGHT; ++y) {
        for (int x = 0; x < WIDTH; ++x) {
            // Mapear coordenadas de pixeles al plano complejo
            double c_re = (x - WIDTH / 2.0) * 4.0 / WIDTH;
            double c_im = (y - HEIGHT / 2.0) * 4.0 / WIDTH;
            
            double z_re = 0, z_im = 0;
            int iter = 0;
            
            while (z_re * z_re + z_im * z_im <= 4 && iter < MAX_ITER) {
                double temp = z_re * z_re - z_im * z_im + c_re;
                z_im = 2 * z_re * z_im + c_im;
                z_re = temp;
                iter++;
            }
            
            // Coloreado simple
            int index = y * WIDTH + x;
            if (iter == MAX_ITER) {
                image[index] = {0, 0, 0}; // Negro interior
            } else {
                image[index] = {
                    static_cast<unsigned char>(iter % 256),
                    static_cast<unsigned char>((iter * 5) % 256),
                    static_cast<unsigned char>((iter * 10) % 256)
                };
            }
        }
    }
}

// Tarea B: Aplicar Filtro de Convolución 2D Pesado
void applyConvolution(const vector<Pixel>& input, vector<Pixel>& output) {
    int offset = KERNEL_SIZE / 2;
    
    for (int y = offset; y < HEIGHT - offset; ++y) {
        for (int x = offset; x < WIDTH - offset; ++x) {
            double r = 0, g = 0, b = 0;
            
            for (int ky = -offset; ky <= offset; ++ky) {
                for (int kx = -offset; kx <= offset; ++kx) {
                    int pixelIndex = (y + ky) * WIDTH + (x + kx);
                    double weight = blurKernel[ky + offset][kx + offset];
                    
                    r += input[pixelIndex].r * weight;
                    g += input[pixelIndex].g * weight;
                    b += input[pixelIndex].b * weight;
                }
            }
            
            int outIndex = y * WIDTH + x;
            output[outIndex] = {
                static_cast<unsigned char>(min(max(int(r), 0), 255)),
                static_cast<unsigned char>(min(max(int(g), 0), 255)),
                static_cast<unsigned char>(min(max(int(b), 0), 255))
            };
        }
    }
}

// Guardar la imagen en formato PPM (Binario P6 para velocidad)
void savePPM(const string& filename, const vector<Pixel>& image) {
    ofstream file(filename, ios::binary);
    file << "P6\n" << WIDTH << " " << HEIGHT << "\n255\n";
    file.write(reinterpret_cast<const char*>(image.data()), image.size() * sizeof(Pixel));
    file.close();
}

int main() {
    // Reservar memoria para 8K (aprox ~100MB por imagen)
    vector<Pixel> image1(WIDTH * HEIGHT);
    vector<Pixel> image2(WIDTH * HEIGHT);

    cout << "Iniciando Tarea A: Generacion de Mandelbrot 8K..." << endl;
    auto startA = high_resolution_clock::now();
    generateMandelbrot(image1);
    auto endA = high_resolution_clock::now();
    auto durationA = duration_cast<milliseconds>(endA - startA);
    cout << "Tiempo Tarea A: " << durationA.count() << " ms\n" << endl;

    cout << "Iniciando Tarea B: Filtro de Convolucion 2D..." << endl;
    auto startB = high_resolution_clock::now();
    applyConvolution(image1, image2);
    auto endB = high_resolution_clock::now();
    auto durationB = duration_cast<milliseconds>(endB - startB);
    cout << "Tiempo Tarea B: " << durationB.count() << " ms\n" << endl;
    
    cout << "Tiempo Total: " << durationA.count() + durationB.count() << " ms\n" << endl;

    cout << "Guardando imagen resultante..." << endl;
    savePPM("output/mandelbrot_filtered.ppm", image2);
    cout << "Proceso finalizado. Imagen guardada en output/mandelbrot_filtered.ppm" << endl;

    return 0;
}