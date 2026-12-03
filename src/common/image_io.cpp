#include "../../include/image_io.h"

#define STB_IMAGE_IMPLEMENTATION
#include "../../third_party/stb/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../../third_party/stb/stb_image_write.h"

#include <cstdio>

uint8_t* input_image(int* width, int* height, const char* filepath) {
    int no_of_channels;
    uint8_t* data = stbi_load(filepath, width, height, &no_of_channels, 1);
    if (!data) {
        fprintf(stderr, "Failed to load %s\n", filepath);
        return nullptr;
    }

    return data;
}

bool create_image(const uint8_t* image, int width, int height, const char* filepath) {
    if (!stbi_write_png(filepath, width, height, 1, image, width)) {
        fprintf(stderr, "Failed to write %s\n", filepath);
        return false;
    }
    return true;
}

void free_image(uint8_t* image) {
    stbi_image_free(image);
}