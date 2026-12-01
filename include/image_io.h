#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <cstdint>

// Loads an image as 8-bit grayscale, row-major (pixel (row, col) = data[row * width + col]).
// Writes the size to *width and *height. Returns nullptr on failure.
// Release the result with free_image(), not delete[] or free().
uint8_t* input_image(int* width, int* height, const char* filepath);

// Saves a grayscale buffer as a PNG. Returns false on failure.
bool create_image(const uint8_t* image, int width, int height, const char* filepath);

// Frees a buffer returned by input_image().
void free_image(uint8_t* image);

#endif // IMAGE_IO_H