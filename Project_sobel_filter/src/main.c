/*
 * INF560
 *
 * Image Filtering Project
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>
#include <mpi.h>
#include <omp.h>

#include "gif_lib.h"

/* Set this macro to 1 to enable debugging information */
#define SOBELF_DEBUG 0

/* Represent one pixel from the image */
typedef struct pixel
{
    int r ; /* Red */
    int g ; /* Green */
    int b ; /* Blue */
} pixel ;

/* Represent one GIF image (animated or not) */
typedef struct animated_gif
{
    int n_images ; /* Number of images */
    int * width ; /* Width of each image */
    int * height ; /* Height of each image */
    pixel ** p ; /* Pixels of each image */
    GifFileType * g ; /* Internal representation.
                         DO NOT MODIFY */
} animated_gif ;

/*
 * Load a GIF image from a file and return a
 * structure of type animated_gif.
 */
animated_gif *
load_pixels( char * filename ) 
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    GifFileType *g = NULL;
    int n_images = 0;
    int *width = NULL;
    int *height = NULL;

    pixel *global_pixels = NULL;   /* buffer sur le rank 0 */
    int *img_offsets = NULL;       /* offset de chaque image dans le buffer global */
    int total_pixels = 0;
    // J'ai choisi de passer à une représentation en 1D seulement, plus simple vu 
    // la redistribution des pixels en MPI

// Ici on charge le GIF sur le rank 0 pour préparer la distribution
    if (rank == 0)
    {
        int error;
        g = DGifOpenFileName(filename, &error);
        if (!g) return NULL;

        if (DGifSlurp(g) != GIF_OK)
            return NULL;

        n_images = g->ImageCount;

        width = malloc(n_images * sizeof(int));
        height = malloc(n_images * sizeof(int));
        img_offsets = malloc(n_images * sizeof(int));

        ColorMapObject *colmap = g->SColorMap;
        if (!colmap) return NULL;

        /* Calcul taille totale */
        for (int i = 0; i < n_images; i++)
        {
            width[i] = g->SavedImages[i].ImageDesc.Width;
            height[i] = g->SavedImages[i].ImageDesc.Height;
            img_offsets[i] = total_pixels;
            total_pixels += width[i] * height[i];
        }

        global_pixels = malloc(total_pixels * sizeof(pixel));

        /* Conversion en RGB */
        for (int i = 0; i < n_images; i++)
        {
            int npix = width[i] * height[i];
            for (int j = 0; j < npix; j++)
            {
                int c = g->SavedImages[i].RasterBits[j];
                global_pixels[img_offsets[i] + j].r = colmap->Colors[c].Red;
                global_pixels[img_offsets[i] + j].g = colmap->Colors[c].Green;
                global_pixels[img_offsets[i] + j].b = colmap->Colors[c].Blue;
            }
        }
    }

// Broadcast des informations sur le gif, pour que tous les process en disposent

    MPI_Bcast(&n_images, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0)
    {
        width = malloc(n_images * sizeof(int));
        height = malloc(n_images * sizeof(int));
        img_offsets = malloc(n_images * sizeof(int));
    }

    MPI_Bcast(width, n_images, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(height, n_images, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(img_offsets, n_images, MPI_INT, 0, MPI_COMM_WORLD);

// On calcule les paramètres du scatterv/gatherv

    int *counts = calloc(size, sizeof(int));
    int *displs = calloc(size, sizeof(int));

    if (rank == 0)
    {
        for (int i = 0; i < n_images; i++)
        {
            int dest = i % size;
            counts[dest] += width[i] * height[i];
        }

        /* Convertir counts en bytes pour MPI */
        for (int i = 0; i < size; i++)
            counts[i] *= sizeof(pixel);

        displs[0] = 0;
        for (int i = 1; i < size; i++)
            displs[i] = displs[i-1] + counts[i-1];
    }

    /* Broadcast counts pour allocation locale */
    MPI_Bcast(counts, size, MPI_INT, 0, MPI_COMM_WORLD);

    int local_count = counts[rank];
    pixel *local_pixels = malloc(local_count);

// Scatterv: distribue les pixels à chaque process MPI

    MPI_Scatterv(global_pixels,
                 counts,
                 displs,
                 MPI_BYTE,
                 local_pixels,
                 local_count,
                 MPI_BYTE,
                 0,
                 MPI_COMM_WORLD);

// Traitement des pixels par chaque process MPI

    int local_pixel_count = local_count / sizeof(pixel);
    for (int i = 0; i < local_pixel_count; i++)
    {
        local_pixels[i].r = local_pixels[i].r;
    }

// Gatherv: cette fois on rassemble les pixels modifiés par chaque process MPI, le tout sur le rank 0

    MPI_Gatherv(local_pixels,
                local_count,
                MPI_BYTE,
                global_pixels,
                counts,
                displs,
                MPI_BYTE,
                0,
                MPI_COMM_WORLD);

// Dernière étape, on reconstruit la structure 'animated_gif' sur le rank 0

    if (rank == 0)
    {
        animated_gif *image = malloc(sizeof(animated_gif));
        image->n_images = n_images;
        image->width = width;
        image->height = height;
        image->g = g;

        pixel **p = malloc(n_images * sizeof(pixel*));

        for (int i = 0; i < n_images; i++)
        {
            int npix = width[i] * height[i];
            p[i] = &global_pixels[img_offsets[i]];
        }

        image->p = p;
        free(img_offsets);
        free(counts);
        free(displs);
        free(local_pixels);
        return image;
    }

    /* Libération de la mémoire*/
    free(width);
    free(height);
    free(img_offsets);
    free(counts);
    free(displs);
    free(local_pixels);

    return NULL;
}

MPI_Datatype MPI_PIXEL;

void create_pixel_type()
{
    MPI_Type_contiguous(3, MPI_INT, &MPI_PIXEL);
    MPI_Type_commit(&MPI_PIXEL);
}


int 
output_modified_read_gif( char * filename, GifFileType * g ) 
{
    GifFileType * g2 ;
    int error2 ;

#if SOBELF_DEBUG
    printf( "Starting output to file %s\n", filename ) ;
#endif

    g2 = EGifOpenFileName( filename, false, &error2 ) ;
    if ( g2 == NULL )
    {
        fprintf( stderr, "Error EGifOpenFileName %s\n",
                filename ) ;
        return 0 ;
    }

    g2->SWidth = g->SWidth ;
    g2->SHeight = g->SHeight ;
    g2->SColorResolution = g->SColorResolution ;
    g2->SBackGroundColor = g->SBackGroundColor ;
    g2->AspectByte = g->AspectByte ;
    g2->SColorMap = g->SColorMap ;
    g2->ImageCount = g->ImageCount ;
    g2->SavedImages = g->SavedImages ;
    g2->ExtensionBlockCount = g->ExtensionBlockCount ;
    g2->ExtensionBlocks = g->ExtensionBlocks ;

    error2 = EGifSpew( g2 ) ;
    if ( error2 != GIF_OK ) 
    {
        fprintf( stderr, "Error after writing g2: %d <%s>\n", 
                error2, GifErrorString(g2->Error) ) ;
        return 0 ;
    }

    return 1 ;
}


int
store_pixels( char * filename, animated_gif * image )
{
    int n_colors = 0 ;
    pixel ** p ;
    int i, j, k ;
    GifColorType * colormap ;

    /* Initialize the new set of colors */
    colormap = (GifColorType *)malloc( 256 * sizeof( GifColorType ) ) ;
    if ( colormap == NULL ) 
    {
        fprintf( stderr,
                "Unable to allocate 256 colors\n" ) ;
        return 0 ;
    }

    /* Everything is white by default */
    for ( i = 0 ; i < 256 ; i++ ) 
    {
        colormap[i].Red = 255 ;
        colormap[i].Green = 255 ;
        colormap[i].Blue = 255 ;
    }

    /* Change the background color and store it */
    int moy ;
    moy = (
            image->g->SColorMap->Colors[ image->g->SBackGroundColor ].Red
            +
            image->g->SColorMap->Colors[ image->g->SBackGroundColor ].Green
            +
            image->g->SColorMap->Colors[ image->g->SBackGroundColor ].Blue
            )/3 ;
    if ( moy < 0 ) moy = 0 ;
    if ( moy > 255 ) moy = 255 ;

#if SOBELF_DEBUG
    printf( "[DEBUG] Background color (%d,%d,%d) -> (%d,%d,%d)\n",
            image->g->SColorMap->Colors[ image->g->SBackGroundColor ].Red,
            image->g->SColorMap->Colors[ image->g->SBackGroundColor ].Green,
            image->g->SColorMap->Colors[ image->g->SBackGroundColor ].Blue,
            moy, moy, moy ) ;
#endif

    colormap[0].Red = moy ;
    colormap[0].Green = moy ;
    colormap[0].Blue = moy ;

    image->g->SBackGroundColor = 0 ;

    n_colors++ ;

    /* Process extension blocks in main structure */
    for ( j = 0 ; j < image->g->ExtensionBlockCount ; j++ )
    {
        int f ;

        f = image->g->ExtensionBlocks[j].Function ;
        if ( f == GRAPHICS_EXT_FUNC_CODE )
        {
            int tr_color = image->g->ExtensionBlocks[j].Bytes[3] ;

            if ( tr_color >= 0 &&
                    tr_color < 255 )
            {

                int found = -1 ;

                moy = 
                    (
                     image->g->SColorMap->Colors[ tr_color ].Red
                     +
                     image->g->SColorMap->Colors[ tr_color ].Green
                     +
                     image->g->SColorMap->Colors[ tr_color ].Blue
                    ) / 3 ;
                if ( moy < 0 ) moy = 0 ;
                if ( moy > 255 ) moy = 255 ;

#if SOBELF_DEBUG
                printf( "[DEBUG] Transparency color image %d (%d,%d,%d) -> (%d,%d,%d)\n",
                        i,
                        image->g->SColorMap->Colors[ tr_color ].Red,
                        image->g->SColorMap->Colors[ tr_color ].Green,
                        image->g->SColorMap->Colors[ tr_color ].Blue,
                        moy, moy, moy ) ;
#endif

                for ( k = 0 ; k < n_colors ; k++ )
                {
                    if ( 
                            moy == colormap[k].Red
                            &&
                            moy == colormap[k].Green
                            &&
                            moy == colormap[k].Blue
                       )
                    {
                        found = k ;
                    }
                }
                if ( found == -1  ) 
                {
                    if ( n_colors >= 256 ) 
                    {
                        fprintf( stderr, 
                                "Error: Found too many colors inside the image\n"
                               ) ;
                        return 0 ;
                    }

#if SOBELF_DEBUG
                    printf( "[DEBUG]\tNew color %d\n",
                            n_colors ) ;
#endif

                    colormap[n_colors].Red = moy ;
                    colormap[n_colors].Green = moy ;
                    colormap[n_colors].Blue = moy ;


                    image->g->ExtensionBlocks[j].Bytes[3] = n_colors ;

                    n_colors++ ;
                } else
                {
#if SOBELF_DEBUG
                    printf( "[DEBUG]\tFound existing color %d\n",
                            found ) ;
#endif
                    image->g->ExtensionBlocks[j].Bytes[3] = found ;
                }
            }
        }
    }

    for ( i = 0 ; i < image->n_images ; i++ )
    {
        for ( j = 0 ; j < image->g->SavedImages[i].ExtensionBlockCount ; j++ )
        {
            int f ;

            f = image->g->SavedImages[i].ExtensionBlocks[j].Function ;
            if ( f == GRAPHICS_EXT_FUNC_CODE )
            {
                int tr_color = image->g->SavedImages[i].ExtensionBlocks[j].Bytes[3] ;

                if ( tr_color >= 0 &&
                        tr_color < 255 )
                {

                    int found = -1 ;

                    moy = 
                        (
                         image->g->SColorMap->Colors[ tr_color ].Red
                         +
                         image->g->SColorMap->Colors[ tr_color ].Green
                         +
                         image->g->SColorMap->Colors[ tr_color ].Blue
                        ) / 3 ;
                    if ( moy < 0 ) moy = 0 ;
                    if ( moy > 255 ) moy = 255 ;

#if SOBELF_DEBUG
                    printf( "[DEBUG] Transparency color image %d (%d,%d,%d) -> (%d,%d,%d)\n",
                            i,
                            image->g->SColorMap->Colors[ tr_color ].Red,
                            image->g->SColorMap->Colors[ tr_color ].Green,
                            image->g->SColorMap->Colors[ tr_color ].Blue,
                            moy, moy, moy ) ;
#endif

                    for ( k = 0 ; k < n_colors ; k++ )
                    {
                        if ( 
                                moy == colormap[k].Red
                                &&
                                moy == colormap[k].Green
                                &&
                                moy == colormap[k].Blue
                           )
                        {
                            found = k ;
                        }
                    }
                    if ( found == -1  ) 
                    {
                        if ( n_colors >= 256 ) 
                        {
                            fprintf( stderr, 
                                    "Error: Found too many colors inside the image\n"
                                   ) ;
                            return 0 ;
                        }

#if SOBELF_DEBUG
                        printf( "[DEBUG]\tNew color %d\n",
                                n_colors ) ;
#endif

                        colormap[n_colors].Red = moy ;
                        colormap[n_colors].Green = moy ;
                        colormap[n_colors].Blue = moy ;


                        image->g->SavedImages[i].ExtensionBlocks[j].Bytes[3] = n_colors ;

                        n_colors++ ;
                    } else
                    {
#if SOBELF_DEBUG
                        printf( "[DEBUG]\tFound existing color %d\n",
                                found ) ;
#endif
                        image->g->SavedImages[i].ExtensionBlocks[j].Bytes[3] = found ;
                    }
                }
            }
        }
    }

#if SOBELF_DEBUG
    printf( "[DEBUG] Number of colors after background and transparency: %d\n",
            n_colors ) ;
#endif

    p = image->p ;

    /* Find the number of colors inside the image */
    for ( i = 0 ; i < image->n_images ; i++ )
    {

#if SOBELF_DEBUG
        printf( "OUTPUT: Processing image %d (total of %d images) -> %d x %d\n",
                i, image->n_images, image->width[i], image->height[i] ) ;
#endif

        for ( j = 0 ; j < image->width[i] * image->height[i] ; j++ ) 
        {
            int found = 0 ;
            for ( k = 0 ; k < n_colors ; k++ )
            {
                if ( p[i][j].r == colormap[k].Red &&
                        p[i][j].g == colormap[k].Green &&
                        p[i][j].b == colormap[k].Blue )
                {
                    found = 1 ;
                }
            }

            if ( found == 0 ) 
            {
                if ( n_colors >= 256 ) 
                {
                    fprintf( stderr, 
                            "Error: Found too many colors inside the image\n"
                           ) ;
                    return 0 ;
                }

#if SOBELF_DEBUG
                printf( "[DEBUG] Found new %d color (%d,%d,%d)\n",
                        n_colors, p[i][j].r, p[i][j].g, p[i][j].b ) ;
#endif

                colormap[n_colors].Red = p[i][j].r ;
                colormap[n_colors].Green = p[i][j].g ;
                colormap[n_colors].Blue = p[i][j].b ;
                n_colors++ ;
            }
        }
    }

#if SOBELF_DEBUG
    printf( "OUTPUT: found %d color(s)\n", n_colors ) ;
#endif


    /* Round up to a power of 2 */
    if ( n_colors != (1 << GifBitSize(n_colors) ) )
    {
        n_colors = (1 << GifBitSize(n_colors) ) ;
    }

#if SOBELF_DEBUG
    printf( "OUTPUT: Rounding up to %d color(s)\n", n_colors ) ;
#endif

    /* Change the color map inside the animated gif */
    ColorMapObject * cmo ;

    cmo = GifMakeMapObject( n_colors, colormap ) ;
    if ( cmo == NULL )
    {
        fprintf( stderr, "Error while creating a ColorMapObject w/ %d color(s)\n",
                n_colors ) ;
        return 0 ;
    }

    image->g->SColorMap = cmo ;

    /* Update the raster bits according to color map */
    for ( i = 0 ; i < image->n_images ; i++ )
    {
        for ( j = 0 ; j < image->width[i] * image->height[i] ; j++ ) 
        {
            int found_index = -1 ;
            for ( k = 0 ; k < n_colors ; k++ ) 
            {
                if ( p[i][j].r == image->g->SColorMap->Colors[k].Red &&
                        p[i][j].g == image->g->SColorMap->Colors[k].Green &&
                        p[i][j].b == image->g->SColorMap->Colors[k].Blue )
                {
                    found_index = k ;
                }
            }

            if ( found_index == -1 ) 
            {
                fprintf( stderr,
                        "Error: Unable to find a pixel in the color map\n" ) ;
                return 0 ;
            }

            image->g->SavedImages[i].RasterBits[j] = found_index ;
        }
    }


    /* Write the final image */
    if ( !output_modified_read_gif( filename, image->g ) ) { return 0 ; }

    return 1 ;
}

void apply_gray_filter(animated_gif *image)
{
    int i, j;
    pixel **p = image->p;

    // Boucle OpenMP ajoutée
    #pragma omp parallel for private(j) schedule(static)
    for (i = 0; i < image->n_images; i++)
    {
        for (j = 0; j < image->width[i] * image->height[i]; j++)
        {
            int moy;

            moy = (p[i][j].r + p[i][j].g + p[i][j].b) / 3;

            if (moy < 0) moy = 0;
            if (moy > 255) moy = 255;

            p[i][j].r = moy;
            p[i][j].g = moy;
            p[i][j].b = moy;
        }
    }
}

#define CONV(l,c,nb_c) \
    (l)*(nb_c)+(c)

void apply_gray_line(animated_gif *image)
{
    int i, j, k;
    pixel **p = image->p;

    // Boucle OpenMP ajoutée
    #pragma omp parallel for private(j,k) schedule(static)
    for (i = 0; i < image->n_images; i++)
    {
        for (j = 0; j < 10; j++)
        {
            for (k = image->width[i]/2; k < image->width[i]; k++)
            {
                p[i][CONV(j,k,image->width[i])].r = 0;
                p[i][CONV(j,k,image->width[i])].g = 0;
                p[i][CONV(j,k,image->width[i])].b = 0;
            }
        }
    }
}

void apply_blur_filter(animated_gif *image, int size, int threshold)
{
    int i, j, k;
    int width, height;
    int end = 0;
    int n_iter = 0;

    pixel **p = image->p;
    pixel *new;

    #pragma omp parallel for private(j,k,width,height,new,end,n_iter)
    for (i = 0; i < image->n_images; i++)
    {
        width = image->width[i];
        height = image->height[i];
        n_iter = 0;

        new = (pixel *)malloc(width * height * sizeof(pixel));

        do
        {
            end = 1;
            n_iter++;

            const int h10 = height / 10;
            const int h90 = (9 * height) / 10;

            #pragma omp parallel for collapse(2)
            for (j = 0; j < height-1; j++)
            {
                for (k = 0; k < width-1; k++)
                {
                    new[CONV(j,k,width)] = p[i][CONV(j,k,width)];
                }
            }

            #pragma omp parallel for collapse(2)
            for (j = size; j < h10 - size; j++)
            {
                for (k = size; k < width-size; k++)
                {
                    int stencil_j, stencil_k;
                    int t_r = 0, t_g = 0, t_b = 0;

                    for (stencil_j = -size; stencil_j <= size; stencil_j++)
                        for (stencil_k = -size; stencil_k <= size; stencil_k++)
                        {
                            pixel px = p[i][CONV(j+stencil_j,k+stencil_k,width)];
                            t_r += px.r;
                            t_g += px.g;
                            t_b += px.b;
                        }

                    int div = (2*size+1)*(2*size+1);

                    new[CONV(j,k,width)].r = t_r/div;
                    new[CONV(j,k,width)].g = t_g/div;
                    new[CONV(j,k,width)].b = t_b/div;
                }
            }

            #pragma omp parallel for collapse(2)
            for (j = h10 - size; j < h90 + size; j++)
            {
                for (k = size; k < width-size; k++)
                {
                    new[CONV(j,k,width)] = p[i][CONV(j,k,width)];
                }
            }

            #pragma omp parallel for collapse(2)
            for (j = h90 + size; j < height-size; j++)
            {
                for (k = size; k < width-size; k++)
                {
                    int stencil_j, stencil_k;
                    int t_r = 0, t_g = 0, t_b = 0;

                    for (stencil_j = -size; stencil_j <= size; stencil_j++)
                        for (stencil_k = -size; stencil_k <= size; stencil_k++)
                        {
                            pixel px = p[i][CONV(j+stencil_j,k+stencil_k,width)];
                            t_r += px.r;
                            t_g += px.g;
                            t_b += px.b;
                        }

                    int div = (2*size+1)*(2*size+1);

                    new[CONV(j,k,width)].r = t_r/div;
                    new[CONV(j,k,width)].g = t_g/div;
                    new[CONV(j,k,width)].b = t_b/div;
                }
            }

            int global_end = 1;

            #pragma omp parallel for collapse(2) reduction(&&:global_end)
            for (j = 1; j < height-1; j++)
            {
                for (k = 1; k < width-1; k++)
                {
                    float diff_r = new[CONV(j,k,width)].r - p[i][CONV(j,k,width)].r;
                    float diff_g = new[CONV(j,k,width)].g - p[i][CONV(j,k,width)].g;
                    float diff_b = new[CONV(j,k,width)].b - p[i][CONV(j,k,width)].b;

                    int local_ok =
                        !(diff_r > threshold || -diff_r > threshold ||
                          diff_g > threshold || -diff_g > threshold ||
                          diff_b > threshold || -diff_b > threshold);

                    global_end = global_end && local_ok;

                    p[i][CONV(j,k,width)] = new[CONV(j,k,width)];
                }
            }

            end = global_end;

        } while (threshold > 0 && !end);

        free(new);
    }
}

void apply_sobel_filter(animated_gif *image)
{
    int i, j, k;
    int width, height;

    pixel **p = image->p;

    #pragma omp parallel for private(j,k,width,height)
    for (i = 0; i < image->n_images; i++)
    {
        width = image->width[i];
        height = image->height[i];

        pixel *sobel = (pixel *)malloc(width * height * sizeof(pixel));

        #pragma omp parallel for collapse(2)
        for (j = 1; j < height-1; j++)
        {
            for (k = 1; k < width-1; k++)
            {
                int pixel_blue_no = p[i][CONV(j-1,k-1,width)].b;
                int pixel_blue_n  = p[i][CONV(j-1,k  ,width)].b;
                int pixel_blue_ne = p[i][CONV(j-1,k+1,width)].b;

                int pixel_blue_so = p[i][CONV(j+1,k-1,width)].b;
                int pixel_blue_s  = p[i][CONV(j+1,k  ,width)].b;
                int pixel_blue_se = p[i][CONV(j+1,k+1,width)].b;

                int pixel_blue_o  = p[i][CONV(j  ,k-1,width)].b;
                int pixel_blue_e  = p[i][CONV(j  ,k+1,width)].b;

                float deltaX = -pixel_blue_no + pixel_blue_ne
                               -2*pixel_blue_o + 2*pixel_blue_e
                               -pixel_blue_so + pixel_blue_se;

                float deltaY = pixel_blue_se + 2*pixel_blue_s + pixel_blue_so
                               -pixel_blue_ne - 2*pixel_blue_n - pixel_blue_no;

                float val = sqrt(deltaX*deltaX + deltaY*deltaY) / 4;

                if (val > 50)
                {
                    sobel[CONV(j,k,width)].r = 255;
                    sobel[CONV(j,k,width)].g = 255;
                    sobel[CONV(j,k,width)].b = 255;
                }
                else
                {
                    sobel[CONV(j,k,width)].r = 0;
                    sobel[CONV(j,k,width)].g = 0;
                    sobel[CONV(j,k,width)].b = 0;
                }
            }
        }

        #pragma omp parallel for collapse(2)
        for (j = 1; j < height-1; j++)
        {
            for (k = 1; k < width-1; k++)
            {
                p[i][CONV(j,k,width)] = sobel[CONV(j,k,width)];
            }
        }

        free(sobel);
    }
}

/*
 * Main entry point
 */
int 
main( int argc, char ** argv )
{
    char * input_filename ; 
    char * output_filename ;
    animated_gif * image ;
    struct timeval t1, t2;
    double duration ;

    int mpi_rank, mpi_number, mpi_provided_thread_support ;

    MPI_Init_thread( &argc, &argv, MPI_THREAD_MULTIPLE, &mpi_provided_thread_support ) ;
    MPI_Comm_rank( MPI_COMM_WORLD, &mpi_rank ) ;
    MPI_Comm_size( MPI_COMM_WORLD, &mpi_number ) ;

    /* Check command-line arguments */
    if ( argc < 3 )
    {
        fprintf( stderr, "Usage: %s input.gif output.gif \n", argv[0] ) ;
        return 1 ;
    }

    input_filename = argv[1] ;
    output_filename = argv[2] ;

    /* IMPORT Timer start */
    gettimeofday(&t1, NULL);

    /* Load file and store the pixels in array */
    image = load_pixels( input_filename ) ;
    if ( image == NULL && mpi_rank == 0 ) { 
        MPI_Finalize();
        return 1 ; 
    }

    /* IMPORT Timer stop */
    gettimeofday(&t2, NULL);

    duration = (t2.tv_sec -t1.tv_sec)+((t2.tv_usec-t1.tv_usec)/1e6);

    if ( mpi_rank == 0 )
    {
        printf( "GIF loaded from file %s with %d image(s) in %lf s\n", 
                input_filename, image->n_images, duration ) ;
    }

    /* Only rank 0 continues with processing */
    if ( mpi_rank == 0 )
    {
        /* FILTER Timer start */
        gettimeofday(&t1, NULL);

        /* Convert the pixels into grayscale */
        apply_gray_filter( image ) ;

        /* Apply blur filter with convergence value */
        apply_blur_filter( image, 5, 20 ) ;

        /* Apply sobel filter on pixels */
        apply_sobel_filter( image ) ;

        /* FILTER Timer stop */
        gettimeofday(&t2, NULL);

        duration = (t2.tv_sec -t1.tv_sec)+((t2.tv_usec-t1.tv_usec)/1e6);

        printf( "SOBEL done in %lf s\n", duration ) ;

        /* EXPORT Timer start */
        gettimeofday(&t1, NULL);

        /* Store file from array of pixels to GIF file */
        if ( !store_pixels( output_filename, image ) ) { 
            MPI_Finalize();
            return 1 ; 
        }

        /* EXPORT Timer stop */
        gettimeofday(&t2, NULL);

        duration = (t2.tv_sec -t1.tv_sec)+((t2.tv_usec-t1.tv_usec)/1e6);

        printf( "Export done in %lf s in file %s\n", duration, output_filename ) ;
    }

    MPI_Finalize();

    return 0 ;
}
