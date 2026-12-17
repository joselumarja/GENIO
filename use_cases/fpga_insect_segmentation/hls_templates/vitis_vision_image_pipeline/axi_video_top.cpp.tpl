#include <ap_int.h>
#include <ap_axi_sdata.h>
#include <hls_stream.h>

#include "common/xf_common.hpp"
#include "common/xf_utility.hpp"
#include "common/xf_infra.hpp"

@INCLUDES@

#define ROWS @ROWS@
#define COLS @COLS@
#define TYPE @TYPE@
#define NPC @NPC@
#define AXI_WIDTH @AXI_WIDTH@

// Vitis AXI Video converters require ap_axiu<W, 1, 1, 1>: TUSER is SOF and TLAST is EOL.
typedef ap_axiu<AXI_WIDTH, 1, 1, 1> axi_word_t;

void @TOP_FUNCTION@(
    hls::stream<axi_word_t>& input_stream,
    hls::stream<axi_word_t>& output_stream
) {
#pragma HLS INTERFACE axis port=input_stream
#pragma HLS INTERFACE axis port=output_stream
#pragma HLS INTERFACE s_axilite port=return bundle=control
@TOP_PRAGMAS@
#pragma HLS DATAFLOW

    xf::cv::Mat<TYPE, ROWS, COLS, NPC> input_mat(ROWS, COLS);

    xf::cv::AXIvideo2xfMat<AXI_WIDTH, TYPE, ROWS, COLS, NPC>(input_stream, input_mat);

@INTERMEDIATE_DECLARATIONS@

@PIPELINE_BODY@

    xf::cv::xfMat2AXIvideo<AXI_WIDTH, @OUTPUT_TYPE@, @OUTPUT_ROWS@, @OUTPUT_COLS@, @OUTPUT_NPC@>(@output_0, output_stream);
}
