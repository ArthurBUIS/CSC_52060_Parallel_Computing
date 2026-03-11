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
#include <string.h>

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
    GifFileType * g ;
    ColorMapObject * colmap ;
    int error ;
    int n_images ;
    int * width ;
    int * height ;
    pixel ** p ;
    int i ;
    animated_gif * image ;

    /* Open the GIF image (read mode) */
    g = DGifOpenFileName( filename, &error ) ;
    if ( g == NULL ) 
    {
        fprintf( stderr, "Error DGifOpenFileName %s\n", filename ) ;
        return NULL ;
    }

    /* Read the GIF image */
    error = DGifSlurp( g ) ;
    if ( error != GIF_OK )
    {
        fprintf( stderr, 
                "Error DGifSlurp: %d <%s>\n", error, GifErrorString(g->Error) ) ;
        return NULL ;
    }

    /* Grab the number of images and the size of each image */
    n_images = g->ImageCount ;

    width = (int *)malloc( n_images * sizeof( int ) ) ;
    if ( width == NULL )
    {
        fprintf( stderr, "Unable to allocate width of size %d\n",
                n_images ) ;
        return 0 ;
    }

    height = (int *)malloc( n_images * sizeof( int ) ) ;
    if ( height == NULL )
    {
        fprintf( stderr, "Unable to allocate height of size %d\n",
                n_images ) ;
        return 0 ;
    }

    /* Fill the width and height */
    for ( i = 0 ; i < n_images ; i++ ) 
    {
        width[i] = g->SavedImages[i].ImageDesc.Width ;
        height[i] = g->SavedImages[i].ImageDesc.Height ;

#if SOBELF_DEBUG
        printf( "Image %d: l:%d t:%d w:%d h:%d interlace:%d localCM:%p\n",
                i, 
                g->SavedImages[i].ImageDesc.Left,
                g->SavedImages[i].ImageDesc.Top,
                g->SavedImages[i].ImageDesc.Width,
                g->SavedImages[i].ImageDesc.Height,
                g->SavedImages[i].ImageDesc.Interlace,
                g->SavedImages[i].ImageDesc.ColorMap
                ) ;
#endif
    }


    /* Get the global colormap */
    colmap = g->SColorMap ;
    if ( colmap == NULL ) 
    {
        fprintf( stderr, "Error global colormap is NULL\n" ) ;
        return NULL ;
    }

#if SOBELF_DEBUG
    printf( "Global color map: count:%d bpp:%d sort:%d\n",
            g->SColorMap->ColorCount,
            g->SColorMap->BitsPerPixel,
            g->SColorMap->SortFlag
            ) ;
#endif

    /* Allocate the array of pixels to be returned */
    p = (pixel **)malloc( n_images * sizeof( pixel * ) ) ;
    if ( p == NULL )
    {
        fprintf( stderr, "Unable to allocate array of %d images\n",
                n_images ) ;
        return NULL ;
    }

    for ( i = 0 ; i < n_images ; i++ ) 
    {
        p[i] = (pixel *)malloc( width[i] * height[i] * sizeof( pixel ) ) ;
        if ( p[i] == NULL )
        {
        fprintf( stderr, "Unable to allocate %d-th array of %d pixels\n",
                i, width[i] * height[i] ) ;
        return NULL ;
        }
    }
    
    /* Fill pixels */

    /* For each image */
    for ( i = 0 ; i < n_images ; i++ )
    {
        int j ;

        /* Get the local colormap if needed */
        if ( g->SavedImages[i].ImageDesc.ColorMap )
        {

            /* TODO No support for local color map */
            fprintf( stderr, "Error: application does not support local colormap\n" ) ;
            return NULL ;

            colmap = g->SavedImages[i].ImageDesc.ColorMap ;
        }

        /* Traverse the image and fill pixels */
        for ( j = 0 ; j < width[i] * height[i] ; j++ ) 
        {
            int c ;

            c = g->SavedImages[i].RasterBits[j] ;

            p[i][j].r = colmap->Colors[c].Red ;
            p[i][j].g = colmap->Colors[c].Green ;
            p[i][j].b = colmap->Colors[c].Blue ;
        }
    }

    /* Allocate image info */
    image = (animated_gif *)malloc( sizeof(animated_gif) ) ;
    if ( image == NULL ) 
    {
        fprintf( stderr, "Unable to allocate memory for animated_gif\n" ) ;
        return NULL ;
    }

    /* Fill image fields */
    image->n_images = n_images ;
    image->width = width ;
    image->height = height ;
    image->p = p ;
    image->g = g ;

#if SOBELF_DEBUG
    printf( "-> GIF w/ %d image(s) with first image of size %d x %d\n",
            image->n_images, image->width[0], image->height[0] ) ;
#endif

    return image ;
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

void apply_gray_filter( animated_gif * image, int rank, int nb_proc )
{
    pixel ** p = image->p ;

    // Distribuer les images entre les ranks
    int n = image->n_images ;
    int start = rank * n / nb_proc ;
    int end   = (rank + 1) * n / nb_proc ;

    // Chaque rank traite sa tranche
    int i, j ;
    for ( i = start ; i < end ; i++ )
    {
        int size = image->width[i] * image->height[i] ;

        #pragma omp parallel for schedule(static)
        for ( j = 0 ; j < size ; j++ )
        {
            int moy = (p[i][j].r + p[i][j].g + p[i][j].b) / 3 ;
            if ( moy < 0 )   moy = 0 ;
            if ( moy > 255 ) moy = 255 ;

            p[i][j].r = moy ;
            p[i][j].g = moy ;
            p[i][j].b = moy ;
        }
    }

    // Synchronisation : rank 0 récupère les pixels de tous les ranks
    // et on envoie et reçoit les tableaux pixel de chaque image
    if ( rank != 0 )
    {
        for ( i = start ; i < end ; i++ )
        {
            int size = image->width[i] * image->height[i] ;
            MPI_Send( p[i], size * sizeof(pixel), MPI_BYTE, 0, i, MPI_COMM_WORLD ) ;
        }
    }
    else
    {
        int r ;
        for ( r = 1 ; r < nb_proc ; r++ )
        {
            int r_start = r * n / nb_proc ;
            int r_end   = (r + 1) * n / nb_proc ;
            for ( i = r_start ; i < r_end ; i++ )
            {
                int size = image->width[i] * image->height[i] ;
                MPI_Recv( p[i], size * sizeof(pixel), MPI_BYTE, r, i, MPI_COMM_WORLD, MPI_STATUS_IGNORE ) ;
            }
        }
    }
}

#define CONV(l,c,nb_c) \
    (l)*(nb_c)+(c)

void apply_gray_line( animated_gif * image ) 
{
    int i, j, k ;
    pixel ** p ;

    p = image->p ;

    for ( i = 0 ; i < image->n_images ; i++ )
    {
        for ( j = 0 ; j < 10 ; j++ )
        {
            for ( k = image->width[i]/2 ; k < image->width[i] ; k++ )
            {
            p[i][CONV(j,k,image->width[i])].r = 0 ;
            p[i][CONV(j,k,image->width[i])].g = 0 ;
            p[i][CONV(j,k,image->width[i])].b = 0 ;
            }
        }
    }
}

void apply_blur_filter( animated_gif * image, int size, int threshold,
                                 int rank, int nb_proc )
{
    int i, j, k ;
    pixel ** p = image->p ;
    int n = image->n_images ;

    int start = rank * n / nb_proc ;
    int end_img = (rank + 1) * n / nb_proc ;

    for ( i = start ; i < end_img ; i++ )
    {
        int width  = image->width[i] ;
        int height = image->height[i] ;
        int end    = 0 ;
        int n_iter = 0 ;

        pixel * new = (pixel *)malloc(width * height * sizeof(pixel)) ;

        do
        {
            end = 1 ;
            n_iter++ ;

            /* Étape 1 — copie brute (fidèle à l'original) */
            #pragma omp parallel for collapse(2) schedule(static)
            for ( j = 0 ; j < height-1 ; j++ )
                for ( k = 0 ; k < width-1 ; k++ )
                {
                    new[CONV(j,k,width)].r = p[i][CONV(j,k,width)].r ;
                    new[CONV(j,k,width)].g = p[i][CONV(j,k,width)].g ;
                    new[CONV(j,k,width)].b = p[i][CONV(j,k,width)].b ;
                }

            /* Étape 2 — blur top 10% */
            #pragma omp parallel for collapse(2) schedule(static)
            for ( j = size ; j < height/10-size ; j++ )
            {
                for ( k = size ; k < width-size ; k++ )
                {
                    int stencil_j, stencil_k ;
                    int t_r = 0, t_g = 0, t_b = 0 ;

                    for ( stencil_j = -size ; stencil_j <= size ; stencil_j++ )
                        for ( stencil_k = -size ; stencil_k <= size ; stencil_k++ )
                        {
                            t_r += p[i][CONV(j+stencil_j,k+stencil_k,width)].r ;
                            t_g += p[i][CONV(j+stencil_j,k+stencil_k,width)].g ;
                            t_b += p[i][CONV(j+stencil_j,k+stencil_k,width)].b ;
                        }

                    int denom = (2*size+1)*(2*size+1) ;
                    new[CONV(j,k,width)].r = t_r / denom ;
                    new[CONV(j,k,width)].g = t_g / denom ;
                    new[CONV(j,k,width)].b = t_b / denom ;
                }
            }

            /* Étape 3 — copie middle 80% */
            #pragma omp parallel for collapse(2) schedule(static)
            for ( j = height/10-size ; j < height*9/10+size ; j++ )
                for ( k = size ; k < width-size ; k++ )
                {
                    new[CONV(j,k,width)].r = p[i][CONV(j,k,width)].r ;
                    new[CONV(j,k,width)].g = p[i][CONV(j,k,width)].g ;
                    new[CONV(j,k,width)].b = p[i][CONV(j,k,width)].b ;
                }

            /* Étape 4 — blur bottom 10% */
            #pragma omp parallel for collapse(2) schedule(static)
            for ( j = height*9/10+size ; j < height-size ; j++ )
            {
                for ( k = size ; k < width-size ; k++ )
                {
                    int stencil_j, stencil_k ;
                    int t_r = 0, t_g = 0, t_b = 0 ;

                    for ( stencil_j = -size ; stencil_j <= size ; stencil_j++ )
                        for ( stencil_k = -size ; stencil_k <= size ; stencil_k++ )
                        {
                            t_r += p[i][CONV(j+stencil_j,k+stencil_k,width)].r ;
                            t_g += p[i][CONV(j+stencil_j,k+stencil_k,width)].g ;
                            t_b += p[i][CONV(j+stencil_j,k+stencil_k,width)].b ;
                        }

                    int denom = (2*size+1)*(2*size+1) ;
                    new[CONV(j,k,width)].r = t_r / denom ;
                    new[CONV(j,k,width)].g = t_g / denom ;
                    new[CONV(j,k,width)].b = t_b / denom ;
                }
            }

            /* Étape 5 — convergence check + copie new -> p[i] */
            /* 'end' commence à 1, on le met à 0 si un pixel dépasse le threshold */
            #pragma omp parallel for collapse(2) schedule(static) reduction(&:end)
            for ( j = 1 ; j < height-1 ; j++ )
            {
                for ( k = 1 ; k < width-1 ; k++ )
                {
                    float diff_r = new[CONV(j,k,width)].r - p[i][CONV(j,k,width)].r ;
                    float diff_g = new[CONV(j,k,width)].g - p[i][CONV(j,k,width)].g ;
                    float diff_b = new[CONV(j,k,width)].b - p[i][CONV(j,k,width)].b ;

                    if ( diff_r > threshold || -diff_r > threshold ||
                         diff_g > threshold || -diff_g > threshold ||
                         diff_b > threshold || -diff_b > threshold )
                    {
                        end = 0 ; /* reduction(&:end) : AND sur tous les threads */
                    }

                    p[i][CONV(j,k,width)].r = new[CONV(j,k,width)].r ;
                    p[i][CONV(j,k,width)].g = new[CONV(j,k,width)].g ;
                    p[i][CONV(j,k,width)].b = new[CONV(j,k,width)].b ;
                }
            }

        } while ( threshold > 0 && !end ) ;

        free(new) ;
    }

    /* MPI Gather — même pattern */
    if ( rank != 0 )
    {
        for ( i = start ; i < end_img ; i++ )
        {
            int size_px = image->width[i] * image->height[i] ;
            MPI_Send( p[i], size_px * sizeof(pixel), MPI_BYTE, 0, i, MPI_COMM_WORLD ) ;
        }
    }
    else
    {
        int r ;
        for ( r = 1 ; r < nb_proc ; r++ )
        {
            int r_start = r * n / nb_proc ;
            int r_end   = (r + 1) * n / nb_proc ;
            for ( i = r_start ; i < r_end ; i++ )
            {
                int size_px = image->width[i] * image->height[i] ;
                MPI_Recv( p[i], size_px * sizeof(pixel), MPI_BYTE, r, i, MPI_COMM_WORLD, MPI_STATUS_IGNORE ) ;
            }
        }
    }
}

void apply_sobel_filter( animated_gif * image, int rank, int nb_proc )
{
    int i, j, k ;
    pixel ** p = image->p ;
    int n = image->n_images ;

    int start = rank * n / nb_proc ;
    int end   = (rank + 1) * n / nb_proc ;

    for ( i = start ; i < end ; i++ )
    {
        int width  = image->width[i] ;
        int height = image->height[i] ;

        pixel * sobel = (pixel *)malloc(width * height * sizeof(pixel)) ;

        // Initialise les bords à 0
        memset(sobel, 0, width * height * sizeof(pixel)) ;

        #pragma omp parallel for collapse(2) schedule(static)
        for ( j = 1 ; j < height-1 ; j++ )
        {
            for ( k = 1 ; k < width-1 ; k++ )
            {
                int pixel_blue_no = p[i][CONV(j-1,k-1,width)].b ;
                int pixel_blue_n  = p[i][CONV(j-1,k  ,width)].b ;
                int pixel_blue_ne = p[i][CONV(j-1,k+1,width)].b ;
                int pixel_blue_so = p[i][CONV(j+1,k-1,width)].b ;
                int pixel_blue_s  = p[i][CONV(j+1,k  ,width)].b ;
                int pixel_blue_se = p[i][CONV(j+1,k+1,width)].b ;
                int pixel_blue_o  = p[i][CONV(j  ,k-1,width)].b ;
                int pixel_blue_e  = p[i][CONV(j  ,k+1,width)].b ;

                float deltaX = -pixel_blue_no + pixel_blue_ne
                               - 2*pixel_blue_o + 2*pixel_blue_e
                               - pixel_blue_so + pixel_blue_se ;

                float deltaY =  pixel_blue_se + 2*pixel_blue_s + pixel_blue_so
                               - pixel_blue_ne - 2*pixel_blue_n - pixel_blue_no ;

                float val = sqrt(deltaX*deltaX + deltaY*deltaY) / 4 ;

                int color = (val > 50) ? 255 : 0 ;
                sobel[CONV(j,k,width)].r = color ;
                sobel[CONV(j,k,width)].g = color ;
                sobel[CONV(j,k,width)].b = color ;
            }
        }

        // Recopie sobel -> p[i]
        #pragma omp parallel for schedule(static)
        for ( j = 0 ; j < width * height ; j++ )
        {
            p[i][j].r = sobel[j].r ;
            p[i][j].g = sobel[j].g ;
            p[i][j].b = sobel[j].b ;
        }

        free(sobel) ;
    }

    // MPI Gather — même pattern que gray_filter
    if ( rank != 0 )
    {
        for ( i = start ; i < end ; i++ )
        {
            int size = image->width[i] * image->height[i] ;
            MPI_Send( p[i], size * sizeof(pixel), MPI_BYTE, 0, i, MPI_COMM_WORLD ) ;
        }
    }
    else
    {
        int r ;
        for ( r = 1 ; r < nb_proc ; r++ )
        {
            int r_start = r * n / nb_proc ;
            int r_end   = (r + 1) * n / nb_proc ;
            for ( i = r_start ; i < r_end ; i++ )
            {
                int size = image->width[i] * image->height[i] ;
                MPI_Recv( p[i], size * sizeof(pixel), MPI_BYTE, r, i, MPI_COMM_WORLD, MPI_STATUS_IGNORE ) ;
            }
        }
    }
}

/*
 * Main entry point
 */
int main( int argc, char ** argv )
{
    char * input_filename ;
    char * output_filename ;
    animated_gif * image ;
    struct timeval t1, t2 ;
    double duration ;

    int rank, nb_proc ;

    /* Init MPI */
    MPI_Init( &argc, &argv ) ;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank ) ;
    MPI_Comm_size( MPI_COMM_WORLD, &nb_proc ) ;

    if ( argc < 3 )
    {
        if ( rank == 0 )
            fprintf( stderr, "Usage: %s input.gif output.gif\n", argv[0] ) ;
        MPI_Finalize() ;
        return 1 ;
    }

    input_filename  = argv[1] ;
    output_filename = argv[2] ;

    /* -------------------------------------------------- */
    /* IMPORT : rank 0 charge, puis broadcast vers tous   */
    /* -------------------------------------------------- */

    if ( rank == 0 )
    {
        gettimeofday(&t1, NULL) ;
        image = load_pixels( input_filename ) ;
        if ( image == NULL )
        {
            MPI_Abort( MPI_COMM_WORLD, 1 ) ;
            return 1 ;
        }
        gettimeofday(&t2, NULL) ;
        duration = (t2.tv_sec-t1.tv_sec) + (t2.tv_usec-t1.tv_usec)/1e6 ;
        printf( "GIF loaded from file %s with %d image(s) in %lf s\n",
                input_filename, image->n_images, duration ) ;
    }
    else
    {
        /* Les autres ranks allouent une coquille vide */
        image = (animated_gif *)malloc( sizeof(animated_gif) ) ;
        image->g = NULL ;
    }

    /* Broadcast n_images */
    MPI_Bcast( &image->n_images, 1, MPI_INT, 0, MPI_COMM_WORLD ) ;

    /* Broadcast width[] et height[] */
    if ( rank != 0 )
    {
        image->width  = (int *)malloc( image->n_images * sizeof(int) ) ;
        image->height = (int *)malloc( image->n_images * sizeof(int) ) ;
    }
    MPI_Bcast( image->width,  image->n_images, MPI_INT, 0, MPI_COMM_WORLD ) ;
    MPI_Bcast( image->height, image->n_images, MPI_INT, 0, MPI_COMM_WORLD ) ;

    /* Broadcast pixels de chaque image */
    if ( rank != 0 )
    {
        image->p = (pixel **)malloc( image->n_images * sizeof(pixel *) ) ;
        for ( int i = 0 ; i < image->n_images ; i++ )
            image->p[i] = (pixel *)malloc(
                image->width[i] * image->height[i] * sizeof(pixel) ) ;
    }
    for ( int i = 0 ; i < image->n_images ; i++ )
    {
        int size_px = image->width[i] * image->height[i] ;
        MPI_Bcast( image->p[i], size_px * sizeof(pixel), MPI_BYTE, 0, MPI_COMM_WORLD ) ;
    }

    /* -------------------------------------------------- */
    /* FILTER                                             */
    /* -------------------------------------------------- */

    gettimeofday(&t1, NULL) ;

    apply_gray_filter( image, rank, nb_proc ) ;
    apply_blur_filter( image, 5, 20, rank, nb_proc ) ;
    apply_sobel_filter( image, rank, nb_proc ) ;

    gettimeofday(&t2, NULL) ;
    duration = (t2.tv_sec-t1.tv_sec) + (t2.tv_usec-t1.tv_usec)/1e6 ;

    if ( rank == 0 )
        printf( "SOBEL done in %lf s\n", duration ) ;

    /* -------------------------------------------------- */
    /* EXPORT : seulement rank 0                          */
    /* -------------------------------------------------- */

    if ( rank == 0 )
    {
        gettimeofday(&t1, NULL) ;

        if ( !store_pixels( output_filename, image ) )
        {
            MPI_Finalize() ;
            return 1 ;
        }

        gettimeofday(&t2, NULL) ;
        duration = (t2.tv_sec-t1.tv_sec) + (t2.tv_usec-t1.tv_usec)/1e6 ;
        printf( "Export done in %lf s in file %s\n", duration, output_filename ) ;
    }

    MPI_Finalize() ;
    return 0 ;
}