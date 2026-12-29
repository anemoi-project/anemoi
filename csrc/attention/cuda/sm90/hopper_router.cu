// SPDX-License-Identifier: Apache-2.0
// Private Hopper experiment: original stable ranking and row packing, reduced
// rejected-rank traffic. Never changes the historical extension's dispatch.
#define MPA_ROUTE_PRECISION_FUNCTION draftattn_hopper_route_precision
#define MPA_MATERIALIZE_ROUTE_FUNCTION draftattn_hopper_materialize_route
#define MPA_ROUTE_DEVICE_OK(properties) \
  ((properties)->major == 9 && (properties)->minor == 0)
#define MPA_ROUTE_DEVICE_LABEL "SM90"
#define MPA_ROUTE_THREADS 256
#define MPA_IMPLICIT_HIGH_PREFIX 1
#define MPA_ROUTE_RETAINED_SCATTER 1
#define MPA_ROUTE_EXPERIMENTAL_PACK 1
#include "../sm120/h3_route_precision.cu"
