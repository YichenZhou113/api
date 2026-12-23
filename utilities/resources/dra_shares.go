// Copyright 2026 NVIDIA CORPORATION
// SPDX-License-Identifier: Apache-2.0

package resources

import (
	"context"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strings"
	"sync"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"

	commonmath "github.com/kai-scheduler/api/utilities/math"
)

const (
	// NanoGPUsPerGPU is the number of nano-GPUs in one GPU. Shares of a GPU are counted in integer
	// nano-GPUs so that adding and removing them is exact.
	NanoGPUsPerGPU = int64(1_000_000_000)

	// gpuShareCapacityName is the device capacity that decides how much of a GPU a share is worth.
	gpuShareCapacityName = "memory"
)

// DRAGPUs is the amount of GPU that DRA claims take: whole devices, and shares of devices that
// several claims can use at once (consumable capacity, KEP-5075).
type DRAGPUs struct {
	// Devices is the number of whole GPU devices.
	Devices int64
	// NanoShares is the sum of the shares, in nano-GPUs.
	NanoShares int64
}

// GPUs returns the devices and shares as a number of GPUs.
func (g DRAGPUs) GPUs() float64 {
	return float64(g.Devices) + g.Shares()
}

// Shares returns the shares as a number of GPUs.
func (g DRAGPUs) Shares() float64 {
	return float64(g.NanoShares) / float64(NanoGPUsPerGPU)
}

// Add returns the sum of g and other, saturating instead of overflowing.
func (g DRAGPUs) Add(other DRAGPUs) DRAGPUs {
	return DRAGPUs{
		Devices:    commonmath.SaturatingAdd(g.Devices, other.Devices),
		NanoShares: commonmath.SaturatingAdd(g.NanoShares, other.NanoShares),
	}
}

// Quantity returns the devices and shares as a quantity of GPUs.
func (g DRAGPUs) Quantity() resource.Quantity {
	quantity := *resource.NewQuantity(g.Devices, resource.DecimalSI)
	if g.NanoShares != 0 {
		quantity.Add(*resource.NewScaledQuantity(g.NanoShares, resource.Nano))
	}
	return quantity
}

type gpuDeviceKey struct {
	driver, pool, device string
}

type gpuDevice struct {
	generation int64
	capacity   map[resourceapi.QualifiedName]resourceapi.DeviceCapacity
}

// GPUDeviceCapacities holds the capacities of the GPU devices published in ResourceSlices. They are
// needed to tell how much of a GPU a claim's share is. A nil value knows no devices.
type GPUDeviceCapacities struct {
	devices   map[gpuDeviceKey]gpuDevice
	shareable []map[resourceapi.QualifiedName]resourceapi.DeviceCapacity

	estimatesLock sync.Mutex
	estimates     map[string]int64
}

// NewGPUDeviceCapacities indexes the GPU devices of the slices. Unallocated claims are estimated
// from the slices for which canHostPending returns true; a nil canHostPending accepts every slice.
func NewGPUDeviceCapacities(
	resourceSlices []*resourceapi.ResourceSlice, canHostPending func(*resourceapi.ResourceSlice) bool,
) *GPUDeviceCapacities {
	capacities := &GPUDeviceCapacities{
		devices:   map[gpuDeviceKey]gpuDevice{},
		estimates: map[string]int64{},
	}
	for _, slice := range resourceSlices {
		if !IsGPUDeviceClass(slice.Spec.Driver) {
			continue
		}
		hostsPending := canHostPending == nil || canHostPending(slice)
		for i := range slice.Spec.Devices {
			device := &slice.Spec.Devices[i]
			// Only these devices can be allocated as shares, so no others are ever looked up.
			if !ptr.Deref(device.AllowMultipleAllocations, false) {
				continue
			}
			key := gpuDeviceKey{driver: slice.Spec.Driver, pool: slice.Spec.Pool.Name, device: device.Name}
			// While a driver updates its pool, slices of the previous generation can still exist.
			if known, found := capacities.devices[key]; !found || slice.Spec.Pool.Generation > known.generation {
				capacities.devices[key] = gpuDevice{generation: slice.Spec.Pool.Generation, capacity: device.Capacity}
			}
			if hostsPending {
				capacities.shareable = append(capacities.shareable, device.Capacity)
			}
		}
	}
	return capacities
}

// AllocatedShare returns how much of its GPU an allocation result takes, in nano-GPUs. isShare is
// false when the result holds a whole device. A share whose size cannot be told, because its device
// is not published or has no memory capacity, counts as a whole GPU.
func (c *GPUDeviceCapacities) AllocatedShare(result *resourceapi.DeviceRequestAllocationResult) (nanoGPUs int64, isShare bool) {
	if result.ShareID == nil {
		return 0, false
	}
	if c == nil {
		return NanoGPUsPerGPU, true
	}
	device, found := c.devices[gpuDeviceKey{driver: result.Driver, pool: result.Pool, device: result.Device}]
	if !found {
		return NanoGPUsPerGPU, true
	}
	name, capacity, found := shareCapacity(device.capacity)
	if !found {
		return NanoGPUsPerGPU, true
	}
	consumed, found := result.ConsumedCapacity[name]
	if !found {
		return NanoGPUsPerGPU, true
	}
	return nanoRatio(consumed, capacity.Value), true
}

// estimateShare returns how much of a GPU each device of an unallocated request will take, in
// nano-GPUs. The exact share depends on the device the request is allocated, so this is the share of
// the largest device that can hold it. found is false if no known device can.
//
// The largest device gives the smallest share: a queue without room for it has no room for the
// request on any device, while a larger estimate would reject requests that fit.
func (c *GPUDeviceCapacities) estimateShare(request *resourceapi.CapacityRequirements) (nanoGPUs int64, found bool) {
	if c == nil || request == nil || len(request.Requests) == 0 || len(c.shareable) == 0 {
		return 0, false
	}

	key := capacityRequestKey(request)
	c.estimatesLock.Lock()
	defer c.estimatesLock.Unlock()
	if estimate, cached := c.estimates[key]; cached {
		return estimate, estimate >= 0
	}

	estimate := int64(-1)
	for _, capacity := range c.shareable {
		share, fits := requestedShare(request, capacity)
		if fits && (estimate < 0 || share < estimate) {
			estimate = share
		}
	}
	c.estimates[key] = estimate
	return estimate, estimate >= 0
}

func capacityRequestKey(request *resourceapi.CapacityRequirements) string {
	parts := make([]string, 0, len(request.Requests))
	for name, quantity := range request.Requests {
		parts = append(parts, string(name)+"="+quantity.String())
	}
	slices.Sort(parts)
	return strings.Join(parts, ",")
}

// requestedShare returns the share of a device with the given capacity that the request would be
// allocated. fits is false if the device cannot hold the request even when it is unused.
func requestedShare(
	request *resourceapi.CapacityRequirements, deviceCapacity map[resourceapi.QualifiedName]resourceapi.DeviceCapacity,
) (nanoGPUs int64, fits bool) {
	for name, requested := range request.Requests {
		capacity, found := deviceCapacity[name]
		if !found {
			return 0, false
		}
		consumed, valid := consumedCapacity(&requested, capacity)
		if !valid || consumed.Cmp(capacity.Value) > 0 {
			return 0, false
		}
	}

	name, capacity, found := shareCapacity(deviceCapacity)
	if !found {
		return NanoGPUsPerGPU, true
	}
	var requested *resource.Quantity
	if quantity, isRequested := request.Requests[name]; isRequested {
		requested = &quantity
	}
	consumed, _ := consumedCapacity(requested, capacity)
	return nanoRatio(consumed, capacity.Value), true
}

// consumedCapacity returns what the DRA allocator would record as consumed for a request. It follows
// calculateConsumedCapacity and violatesPolicy in k8s.io/dynamic-resource-allocation, which are not
// exported. valid is false if the request policy does not allow the request.
func consumedCapacity(requested *resource.Quantity, capacity resourceapi.DeviceCapacity) (consumed resource.Quantity, valid bool) {
	policy := capacity.RequestPolicy
	if requested == nil {
		if policy != nil && policy.Default != nil {
			return *policy.Default, true
		}
		return capacity.Value, true
	}
	if policy == nil {
		return *requested, true
	}

	switch {
	case policy.ValidRange != nil && policy.ValidRange.Min != nil:
		consumed = roundUpToRange(*requested, policy.ValidRange)
		return consumed, policy.ValidRange.Max == nil || consumed.Cmp(*policy.ValidRange.Max) <= 0
	case len(policy.ValidValues) > 0:
		// The API server requires the valid values to be sorted.
		for _, value := range policy.ValidValues {
			if requested.Cmp(value) <= 0 {
				return value, true
			}
		}
		return *requested, false
	}
	return *requested, true
}

func roundUpToRange(requested resource.Quantity, validRange *resourceapi.CapacityRequestPolicyRange) resource.Quantity {
	if requested.Cmp(*validRange.Min) <= 0 {
		return *validRange.Min
	}
	if validRange.Step == nil || validRange.Step.Value() <= 0 {
		return requested
	}
	minimum, step := validRange.Min.Value(), validRange.Step.Value()
	steps := (requested.Value() - minimum) / step
	if (requested.Value()-minimum)%step != 0 {
		steps++
	}
	return *resource.NewQuantity(minimum+steps*step, resource.BinarySI)
}

// shareCapacity finds the capacity that decides the size of a share. Drivers can publish it with or
// without their domain, as "memory" or "gpu.example.com/memory".
func shareCapacity(
	deviceCapacity map[resourceapi.QualifiedName]resourceapi.DeviceCapacity,
) (resourceapi.QualifiedName, resourceapi.DeviceCapacity, bool) {
	if capacity, found := deviceCapacity[gpuShareCapacityName]; found {
		return gpuShareCapacityName, capacity, true
	}
	// Two domains could publish a memory capacity: pick the first by name, so every caller agrees.
	var match resourceapi.QualifiedName
	for name := range deviceCapacity {
		if strings.HasSuffix(string(name), "/"+gpuShareCapacityName) && (match == "" || name < match) {
			match = name
		}
	}
	if match == "" {
		return "", resourceapi.DeviceCapacity{}, false
	}
	return match, deviceCapacity[match], true
}

// nanoRatio returns consumed/total in nano-GPUs, between 0 and one GPU. It rounds down, so that
// shares which fill a device never add up to more than one GPU.
func nanoRatio(consumed, total resource.Quantity) int64 {
	if total.Sign() <= 0 || consumed.Cmp(total) >= 0 {
		return NanoGPUsPerGPU
	}
	if consumed.Sign() <= 0 {
		return 0
	}
	consumedValue, totalValue := consumed.Value(), total.Value()
	if totalValue <= math.MaxInt64/1000 {
		// Value rounds up to whole units, which matters for small totals.
		consumedValue, totalValue = consumed.MilliValue(), total.MilliValue()
	}
	if consumedValue >= totalValue {
		return NanoGPUsPerGPU
	}
	high, low := bits.Mul64(uint64(consumedValue), uint64(NanoGPUsPerGPU))
	ratio, _ := bits.Div64(high, low, uint64(totalValue))
	return int64(ratio)
}

// ExtractDRAGPUsFromClaims returns the GPUs that the claims take, by device class. It counts like
// ExtractDRAGPUResourcesFromClaims, except that a claim for part of a GPU's capacity counts as the
// share of the GPU it was allocated, or is estimated to take while it is unallocated.
func ExtractDRAGPUsFromClaims(
	podResourceClaims []*resourceapi.ResourceClaim, capacities *GPUDeviceCapacities,
) map[string]DRAGPUs {
	gpusByDeviceClass := map[string]DRAGPUs{}
	for _, claim := range podResourceClaims {
		// Skip synthetic extended-resource claims; their GPU count is already in pod.Spec.
		if claim.Annotations[resourceapi.ExtendedResourceClaimAnnotation] == "true" {
			continue
		}
		gpus := DRAGPUs{}
		for i := range claim.Spec.Devices.Requests {
			gpus = gpus.Add(countRequestGPUs(claim, &claim.Spec.Devices.Requests[i], capacities))
		}
		if deviceClassName := getGPUDeviceClassNameFromClaim(claim); deviceClassName != "" && gpus != (DRAGPUs{}) {
			gpusByDeviceClass[deviceClassName] = gpusByDeviceClass[deviceClassName].Add(gpus)
		}
	}
	return gpusByDeviceClass
}

func countRequestGPUs(
	claim *resourceapi.ResourceClaim, request *resourceapi.DeviceRequest, capacities *GPUDeviceCapacities,
) DRAGPUs {
	if !isGPUConsumingRequest(*request) {
		return DRAGPUs{}
	}
	devices := countGPUDevicesFromRequest(claim, request)
	if claim.Status.Allocation != nil {
		if allocated, hasShares := countAllocatedGPUs(claim.Status.Allocation, request.Name, capacities); hasShares {
			return allocated
		}
		return DRAGPUs{Devices: devices}
	}
	if share, found := capacities.estimateShare(request.Exactly.Capacity); found {
		return DRAGPUs{NanoShares: saturatingMultiply(devices, share)}
	}
	return DRAGPUs{Devices: devices}
}

func countAllocatedGPUs(
	allocation *resourceapi.AllocationResult, requestName string, capacities *GPUDeviceCapacities,
) (gpus DRAGPUs, hasShares bool) {
	for i := range allocation.Devices.Results {
		result := &allocation.Devices.Results[i]
		if result.Request != requestName {
			continue
		}
		if share, isShare := capacities.AllocatedShare(result); isShare {
			hasShares = true
			gpus = gpus.Add(DRAGPUs{NanoShares: share})
		} else {
			gpus = gpus.Add(DRAGPUs{Devices: 1})
		}
	}
	return gpus, hasShares
}

func saturatingMultiply(count, value int64) int64 {
	if count > 0 && value > math.MaxInt64/count {
		return math.MaxInt64
	}
	return count * value
}

// NeedsGPUDeviceCapacities reports whether any of the claims requests or holds a share of a GPU, so
// that counting its GPUs needs the device capacities.
func NeedsGPUDeviceCapacities(claims []*resourceapi.ResourceClaim) bool {
	for _, claim := range claims {
		for _, request := range claim.Spec.Devices.Requests {
			if isGPUConsumingRequest(request) && request.Exactly.Capacity != nil && len(request.Exactly.Capacity.Requests) > 0 {
				return true
			}
		}
		if claim.Status.Allocation == nil || !IsGpuResourceClaim(claim) {
			continue
		}
		for _, result := range claim.Status.Allocation.Devices.Results {
			if result.ShareID != nil {
				return true
			}
		}
	}
	return false
}

// FetchGPUDeviceCapacities returns the device capacities needed to count the claims' GPUs, or nil if
// they are not needed. Shares only exist in clusters that serve the v1 API.
func FetchGPUDeviceCapacities(
	ctx context.Context, claims []*resourceapi.ResourceClaim, kubeClient client.Client, draAPIVersion string,
) (*GPUDeviceCapacities, error) {
	if draAPIVersion != "V1" || !NeedsGPUDeviceCapacities(claims) {
		return nil, nil
	}
	sliceList := &resourceapi.ResourceSliceList{}
	// The slices are only read, so a cached client does not need to copy them.
	if err := kubeClient.List(ctx, sliceList, client.UnsafeDisableDeepCopy); err != nil {
		return nil, fmt.Errorf("failed to list resource slices: %w", err)
	}
	resourceSlices := make([]*resourceapi.ResourceSlice, 0, len(sliceList.Items))
	for i := range sliceList.Items {
		resourceSlices = append(resourceSlices, &sliceList.Items[i])
	}
	return NewGPUDeviceCapacities(resourceSlices, nil), nil
}

// DRAGPUResourceList returns the GPUs that the claims take as a resource list keyed by device class.
func DRAGPUResourceList(claims []*resourceapi.ResourceClaim, capacities *GPUDeviceCapacities) v1.ResourceList {
	gpuResources := v1.ResourceList{}
	for deviceClassName, gpus := range ExtractDRAGPUsFromClaims(claims, capacities) {
		gpuResources[v1.ResourceName(deviceClassName)] = gpus.Quantity()
	}
	return gpuResources
}
